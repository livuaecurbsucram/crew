"""Use actual discovered actions, task execution, and packet-level evidence in incident trees."""

import os
from base64 import b64encode

import pytest
from fastmcp import Client
from fastmcp_tasks import call_tool_task
from mcp_types import LATEST_PROTOCOL_VERSION
from scapy.layers.inet import ICMP, IP
from scapy_captures import (
    CLIENT,
    OTHER,
    RESOLVER,
    SERVICE,
    capture_bytes,
    lan_incident,
    overlay_incident,
    path_mtu_incident,
    service_incident,
)

from crew.provider import ProviderClient


def _action(name, save_as, /, **args):
    return {"type": "action", "name": name, "args": args, "save_as": save_as}


async def _run(mcp, tree, inputs):
    task = await call_tool_task(mcp, "execute", {"tree": tree, "inputs": inputs})
    assert (await task.wait(timeout=30)).status == "completed"
    result = (await task.result()).structured_content
    assert result["status"] == "success", result
    return result["outputs"]


def _verify_service(outputs):
    (dns,) = outputs["resolution"]
    assert (dns["client"], dns["server"], dns["rcode"], dns["latency_ms"]) == (
        CLIENT,
        RESOLVER,
        "NOERROR",
        20.0,
    )
    assert dns["answer_count"] == 1
    (tcp,) = outputs["connections"]
    assert (tcp["server"], tcp["server_port"], tcp["status"], tcp["syn_count"]) == (
        SERVICE,
        443,
        "reset",
        2,
    )


@pytest.mark.anyio
async def test_isolate_client_then_distinguish_dns_from_tcp_failure(http_mcp_url):
    trace = {"$output": "client_trace"}
    tree = {
        "type": "sequence",
        "children": [
            _action(
                "scapy_filter_capture",
                "client_trace",
                capture_b64={"$input": "incident"},
                host={"$input": "affected_client"},
            ),
            {
                "type": "parallel",
                "children": [
                    _action("scapy_dns_transactions", "resolution", capture_b64=trace),
                    _action("scapy_tcp_handshakes", "connections", capture_b64=trace),
                    _action("scapy_flow_stats", "traffic", capture_b64=trace),
                ],
            },
            _action(
                "data_transform",
                "refused",
                value={"$output": "connections"},
                steps=[
                    {"op": "filter", "path": ["status"], "value": "reset"},
                    {"op": "project", "fields": {"service": ["server"], "port": ["server_port"]}},
                ],
            ),
        ],
    }
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION) as mcp:
        outputs = await _run(mcp, tree, {"incident": service_incident(), "affected_client": CLIENT})
    _verify_service(outputs)
    assert outputs["refused"] == [{"service": SERVICE, "port": 443}]
    assert sum(flow["packets"] for flow in outputs["traffic"]) == 5
    assert all(OTHER not in (f["a"]["ip"], f["b"]["ip"]) for f in outputs["traffic"])


@pytest.mark.anyio
async def test_correlate_dual_stack_path_mtu_errors_with_quoted_traffic(http_mcp_url):
    trace = {"$input": "wan_capture"}
    tree = {
        "type": "sequence",
        "children": [
            {
                "type": "parallel",
                "children": [
                    _action("scapy_icmp_errors", "control_messages", capture_b64=trace),
                    _action("scapy_flow_stats", "flows", capture_b64=trace, port=443),
                    _action("scapy_capture_summary", "overview", capture_b64=trace),
                ],
            },
            _action(
                "data_transform",
                "bottlenecks",
                value={"$output": "control_messages"},
                steps=[
                    {"op": "filter", "path": ["mtu"], "comparison": "ne", "value": None},
                    {"op": "sort", "by": [{"path": ["mtu"]}]},
                    {
                        "op": "project",
                        "fields": {
                            "router": ["reporter"],
                            "destination": ["quoted", "dst"],
                            "port": ["quoted", "dport"],
                            "mtu": ["mtu"],
                        },
                    },
                ],
            ),
        ],
    }
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION) as mcp:
        outputs = await _run(mcp, tree, {"wan_capture": path_mtu_incident()})
    assert [m["kind"] for m in outputs["control_messages"]] == [
        "fragmentation_needed",
        "packet_too_big",
        "time_exceeded",
    ]
    assert outputs["bottlenecks"] == [
        {"router": "2001:db8::1", "destination": "2001:db8::20", "port": 443, "mtu": 1280},
        {"router": "203.0.113.1", "destination": SERVICE, "port": 443, "mtu": 1400},
    ]
    assert outputs["overview"]["packets"] == 5
    assert len(outputs["flows"]) == 2
    assert all(flow["packets"] == 1 for flow in outputs["flows"])


@pytest.mark.anyio
async def test_distinguish_lease_failure_from_conflicting_address_claims_and_echo_loss(
    http_mcp_url,
):
    trace = {"$input": "access_link"}
    tree = {
        "type": "sequence",
        "children": [
            {
                "type": "parallel",
                "children": [
                    _action("scapy_dhcp_exchanges", "leases", capture_b64=trace),
                    _action("scapy_arp_claims", "ownership", capture_b64=trace),
                    _action("scapy_echo_exchanges", "reachability", capture_b64=trace),
                ],
            },
            _action(
                "data_transform",
                "conflicts",
                value={"$output": "ownership"},
                steps=[{"op": "filter", "path": ["multiple_senders"], "value": True}],
            ),
        ],
    }
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION) as mcp:
        outputs = await _run(mcp, tree, {"access_link": lan_incident()})
    (lease,) = outputs["leases"]
    assert [event["message"] for event in lease["events"]] == [
        "discover",
        "offer",
        "request",
        "ack",
    ]
    assert (lease["assigned_ip"], lease["lease_seconds"], lease["elapsed_ms"]) == (CLIENT, 3600, 15)
    (claim,) = outputs["conflicts"]
    assert (claim["ip"], claim["vlans"]) == (lease["assigned_ip"], [10])
    assert [s["mac"] for s in claim["senders"]] == [lease["client_hardware"], "02:00:00:00:00:0b"]
    assert [(r["status"], r["rtt_ms"]) for r in outputs["reachability"]] == [
        ("answered", 10.0),
        ("unanswered", None),
    ]


@pytest.mark.anyio
async def test_trace_destination_resolves_to_a_local_route_and_assigned_address(http_mcp_url):
    trace = capture_bytes([(0, IP(src="127.0.0.1", dst="127.0.0.1") / ICMP())])
    tree = {
        "type": "sequence",
        "children": [
            {
                "type": "parallel",
                "children": [
                    _action(
                        "scapy_read_capture",
                        "records",
                        capture_b64={"$input": "capture"},
                        fields=["IP.ttl"],
                    ),
                    _action("scapy_interfaces", "adapters"),
                    _action("scapy_route_table", "routes", family="ipv4"),
                    _action("scapy_layer_fields", "dissectors", name="IP"),
                ],
            },
            _action(
                "data_transform",
                "destination",
                value={"$output": "records"},
                steps=[{"op": "get", "path": ["packets", 0, "dst"]}],
            ),
            _action("scapy_route_lookup", "egress", destination={"$output": "destination"}),
        ],
    }
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION) as mcp:
        outputs = await _run(mcp, tree, {"capture": b64encode(trace).decode()})
    assert outputs["egress"]["source"] == outputs["destination"] == "127.0.0.1"
    assert any(outputs["egress"]["source"] in iface["ipv4"] for iface in outputs["adapters"])
    assert any(route["interface"] == outputs["egress"]["interface"] for route in outputs["routes"])
    assert outputs["records"]["packets"][0]["fields"] == {"IP.ttl": 64}
    assert any(row["layer"] == "IP" and "ttl" in row["fields"] for row in outputs["dissectors"])


@pytest.mark.anyio
async def test_follow_dns_answer_into_vxlan_to_distinguish_overlay_from_underlay(http_mcp_url):
    capture = {"$input": "branch_trace"}

    def record_number(source, path, save_as):
        return _action(
            "data_transform",
            save_as,
            value={"$output": source},
            steps=[{"op": "get", "path": path}],
        )

    tree = {
        "type": "sequence",
        "children": [
            {
                "type": "parallel",
                "children": [
                    _action("scapy_dns_transactions", "lookups", capture_b64=capture),
                    _action("scapy_read_capture", "tunnels", capture_b64=capture, layer="VXLAN"),
                ],
            },
            {
                "type": "parallel",
                "children": [
                    record_number("lookups", [0, "response_packet"], "reply"),
                    record_number("tunnels", ["packets", 0, "number"], "encapsulated"),
                ],
            },
            {
                "type": "parallel",
                "children": [
                    _action(
                        "scapy_packet_fields",
                        "answers",
                        capture_b64=capture,
                        packet_number={"$output": "reply"},
                        layer_name="DNSRR",
                    ),
                    _action(
                        "scapy_packet_fields",
                        "destinations",
                        capture_b64=capture,
                        packet_number={"$output": "encapsulated"},
                        layer_name="IP",
                        field_name="dst",
                    ),
                    _action(
                        "scapy_packet_fields",
                        "network",
                        capture_b64=capture,
                        packet_number={"$output": "encapsulated"},
                        layer_name="VXLAN",
                        field_name="vni",
                    ),
                ],
            },
        ],
    }
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION) as mcp:
        outputs = await _run(mcp, tree, {"branch_trace": overlay_incident()})
    assert outputs["reply"] == 2 and outputs["encapsulated"] == 3
    answers = outputs["answers"]["fields"]
    assert [row["value"] for row in answers if row["field"] == "ttl"] == [300, 45]
    alias, address = [row["value"] for row in answers if row["field"] == "rdata"]
    assert alias["text"] == "edge.example."
    outer, inner = outputs["destinations"]["fields"]
    assert outer["value"] == "203.0.113.2" and inner["value"] == address == SERVICE
    assert outputs["network"]["fields"][0]["value"] == 711


SERVICE_PLAN = (
    "Build one reusable incident tree. From the supplied incident capture, first extract packets "
    "for the supplied affected_client and save the resulting capture as client_trace. Using only "
    "that extracted capture, independently check whether DNS questions received answers and how "
    "long they took, and whether TCP connection attempts succeeded, retried or reset. Save the "
    "DNS transactions as resolution and the TCP handshakes as connections."
)


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
async def test_live_models_retrieve_plan_review_and_run_diagnostics(http_mcp_url):
    # A mixed catalog exercises the production vector search path. A local-only catalog uses BM25.
    neighbor = "read_resolver_settings"
    registration = {
        "name": neighbor,
        "description": "Read resolver settings from the operating system.",
        "input_schema": {"type": "object"},
    }
    inputs = {"affected_client": CLIENT, "incident": service_incident()}
    async with (
        ProviderClient(http_mcp_url, [registration], registration_timeout=180),
        Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION, timeout=300) as mcp,
    ):
        search = await mcp.call_tool(
            "search", {"query": "Diagnose unanswered DNS questions in a packet trace", "limit": 20}
        )
        hits = search.structured_content["result"]
        assert hits[0]["name"] == "scapy_dns_transactions", hits
        # The provider and local candidate compete on cosine scores from the live embedding model.
        assert neighbor in {hit["name"] for hit in hits}, hits
        assert 0 < hits[0]["score"] <= 1
        nested = await mcp.call_tool(
            "search",
            {"query": "Read nested DNSRR rdata fields and TTL in one numbered packet", "limit": 5},
        )
        assert nested.structured_content["result"][0]["name"] == "scapy_packet_fields"
        reply = await mcp.call_tool("formulate", {"plan": SERVICE_PLAN, "inputs": inputs})
        proposal = reply.structured_content
        assert proposal["status"] == "ready", proposal
        (review,) = proposal["reviews"]
        assert review["matches"]
        (candidate,) = proposal["trees"]
        leaves = list(_leaves(candidate["tree"]))
        actions = {leaf["name"]: leaf for leaf in leaves}
        assert set(actions) == {
            "scapy_filter_capture",
            "scapy_dns_transactions",
            "scapy_tcp_handshakes",
        }
        for name in ("scapy_dns_transactions", "scapy_tcp_handshakes"):
            assert actions[name]["args"]["capture_b64"] == {"$output": "client_trace"}
        _verify_service(await _run(mcp, candidate["tree"], inputs))


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
async def test_live_completion_dissects_nested_dns_answer_values(http_mcp_url):
    inputs = {"trace": overlay_incident(), "reply_number": 2}
    plan = (
        "Dissect the single packet identified by the supplied reply_number in the supplied trace. "
        "Return every rdata field of its nested DNSRR resource records, with each record's field "
        "path and value. Save the result as answer_values."
    )
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION, timeout=300) as mcp:
        reply = await mcp.call_tool("formulate", {"plan": plan, "inputs": inputs})
        proposal = reply.structured_content
        assert proposal["status"] == "ready" and proposal["reviews"][0]["matches"], proposal
        (candidate,) = proposal["trees"]
        assert "scapy_packet_fields" in {leaf["name"] for leaf in _leaves(candidate["tree"])}
        results = await _run(mcp, candidate["tree"], inputs)
    assert [row["value"] for row in results["answer_values"]["fields"]] == [
        {"bytes": 13, "text": "edge.example."},
        SERVICE,
    ]


def _leaves(node):
    if "children" in node:
        for child in node["children"]:
            yield from _leaves(child)
    elif "child" in node:
        yield from _leaves(node["child"])
    else:
        yield node
