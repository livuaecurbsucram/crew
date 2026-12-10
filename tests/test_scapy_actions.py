"""Exercise capture fidelity and protocol correlations through the built-in leaf contracts."""

import gzip
import struct
from base64 import b64decode, b64encode
from types import SimpleNamespace

import pytest
from scapy.asn1.asn1 import ASN1_TIME_TICKS
from scapy.layers.dns import DNS, DNSQR
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import ARP, Dot1Q, Ether
from scapy.layers.snmp import SNMP, SNMPresponse, SNMPvarbind
from scapy_captures import (
    CLIENT,
    EPOCH,
    OTHER,
    RESOLVER,
    SERVICE,
    capture_bytes,
    overlay_incident,
    service_incident,
)

from crew import scapy_actions
from crew.builtins import default_registry
from crew.scapy_capture import MAX_BYTES, MAX_PACKETS


@pytest.fixture
def call():
    registry = default_registry()

    async def invoke(name, /, **args):
        action = registry.resolve(f"scapy_{name}", "action")
        return await action.handler(action.parse_args(args))

    return invoke


def _b64(data):
    return b64encode(data).decode()


@pytest.mark.anyio
async def test_packet_fields_preserve_nested_records_and_tunnel_layer_positions(call):
    trace = overlay_incident()
    answer = dict(capture_b64=trace, packet_number=2, layer_name="dnsrr", field_name="RDATA")
    first = await call("packet_fields", **answer, limit=1)
    assert first["matched_fields"] == 2
    assert first["fields"] == [
        {
            "layer": "DNSRR",
            "field": "rdata",
            "path": [3, "DNS", "an", 0, "DNSRR", "rdata"],
            "value": {"bytes": 13, "text": "edge.example."},
        }
    ]
    second = await call("packet_fields", **answer, offset=1)
    assert second["fields"][0]["path"] == [3, "DNS", "an", 1, "DNSRR", "rdata"]
    assert second["fields"][0]["value"] == SERVICE
    assert (await call("packet_fields", **answer, offset=2))["fields"] == []

    tunnel = await call(
        "packet_fields", capture_b64=trace, packet_number=3, field_name="dst", layer_name="IP"
    )
    assert [(row["path"], row["value"]) for row in tunnel["fields"]] == [
        ([1, "IP", "dst"], "203.0.113.2"),
        ([5, "IP", "dst"], SERVICE),
    ]
    assert "VXLAN" in tunnel["layers"]


@pytest.mark.anyio
async def test_packet_field_previews_limits_and_capture_validation(call):
    payload = bytes(range(256))
    capture = capture_bytes(
        [(0, IP(src=CLIENT, dst=SERVICE) / UDP(sport=41002, dport=41003) / payload)]
    )
    result = await call(
        "packet_fields", capture_b64=_b64(capture), packet_number=1, layer_name="Raw"
    )
    assert result["fields"][0]["value"] == {"bytes": 256, "hex": payload[:128].hex()}
    missing = await call(
        "packet_fields", capture_b64=_b64(capture), packet_number=1, layer_name="DNSRR"
    )
    assert missing["fields"] == [] and missing["matched_fields"] == 0
    for number in (0, 2):
        with pytest.raises(ValueError):
            await call("packet_fields", capture_b64=_b64(capture), packet_number=number)
    with pytest.raises(ValueError, match="(?i)truncated"):
        await call("packet_fields", capture_b64=_b64(capture + b"x"), packet_number=1)


@pytest.mark.anyio
async def test_nested_snmp_uptime_preserves_oid_and_numeric_time_ticks(call):
    uptime = "1.3.6.1.2.1.1.3.0"
    response = SNMPresponse(id=9, varbindlist=[SNMPvarbind(oid=uptime, value=ASN1_TIME_TICKS(300))])
    record = IP(src=RESOLVER, dst=CLIENT) / UDP(sport=161, dport=49222) / SNMP(PDU=response)
    result = await call(
        "packet_fields",
        capture_b64=_b64(capture_bytes([(0, record)])),
        packet_number=1,
        layer_name="SNMPvarbind",
    )
    fields = {row["field"]: row for row in result["fields"]}
    assert fields["oid"]["value"] == uptime
    assert fields["value"]["value"] == 300
    assert fields["value"]["path"] == [
        3,
        "SNMP",
        "PDU",
        "SNMPresponse",
        "varbindlist",
        0,
        "SNMPvarbind",
        "value",
    ]


def _pcapng_section(order, label, payload, *, linktype, simple=False):
    def block(kind, body):
        size = len(body) + 12
        return struct.pack(order + "II", kind, size) + body + struct.pack(order + "I", size)

    def option(kind, data):
        return struct.pack(order + "HH", kind, len(data)) + data + bytes(-len(data) % 4)

    options = option(2, label) + option(9, b"\x09") + option(14, struct.pack(order + "q", 2))
    idb = block(1, struct.pack(order + "H2xI", linktype, 0) + options + bytes(4))
    padded = payload + bytes(-len(payload) % 4)
    if simple:
        packet = block(3, struct.pack(order + "I", len(payload)) + padded)
    else:
        packet = block(6, struct.pack(order + "5I", 0, 0, 52, len(payload), len(payload)) + padded)
    shb = block(0x0A0D0D0A, struct.pack(order + "IHHq", 0x1A2B3C4D, 1, 0, len(idb) + len(packet)))
    return shb + idb + packet


@pytest.mark.anyio
async def test_mixed_pcapng_sections_and_timestamp_less_records_round_trip(call):
    ip = IP(src=CLIENT, dst=SERVICE) / UDP(sport=40000, dport=443)
    ether = Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") / Dot1Q(vlan=5) / ip
    data = _pcapng_section(">", b"trunk", bytes(ether), linktype=1) + _pcapng_section(
        "<", b"raw-ip", bytes(ip), linktype=228, simple=True
    )
    capture = _b64(gzip.compress(data))
    result = await call("read_capture", capture_b64=capture, fields=["IP.ttl", "Dot1Q.vlan"])
    first, second = result["packets"]
    assert result["matched_packets"] == 2
    assert (first["time_ns"], first["interface"], first["vlans"]) == (2_000_000_052, "trunk", [5])
    assert first["fields"] == {"IP.ttl": 64, "Dot1Q.vlan": 5}
    assert (second["time_ns"], second["interface"], second["linktype"]) == (None, "raw-ip", 228)
    assert second["captured_bytes"] == len(bytes(ip))
    assert second["fields"] == {"IP.ttl": 64}
    assert [(row["section"], row["interface_id"]) for row in (first, second)] == [(0, 0), (1, 0)]
    for selectors, count in [
        ({"interface": "trunk", "vlan": 5}, 1),
        ({"interface": "trunk", "vlan": 0}, 0),
        ({"interface": "raw-ip", "vlan": 5}, 0),
    ]:
        assert (await call("capture_summary", capture_b64=capture, **selectors))["packets"] == count
    with pytest.raises(ValueError, match="(?i)truncated"):
        await call("filter_capture", capture_b64=_b64(data[:-2]))

    # Filtering changes the first section length and retains the second, empty section.
    selected = await call(
        "filter_capture", capture_b64=capture, start_ns=2_000_000_052, end_ns=2_000_000_053
    )
    summary = await call("capture_summary", capture_b64=selected)
    assert summary["packets"] == 1 and summary["interface_counts"] == {"trunk": 1}
    assert summary["first_ns"] == summary["last_ns"] == 2_000_000_052
    assert summary["wire_bytes"] == len(bytes(ether))
    assert b64decode(selected).count(b"\x0a\x0d\x0d\x0a") == 2
    empty = await call("filter_capture", capture_b64=capture, end_ns=2_000_000_052)
    assert (await call("read_capture", capture_b64=empty)) == {"matched_packets": 0, "packets": []}


@pytest.mark.anyio
async def test_classic_pcap_page_selectors_and_original_wire_length(call):
    # A snaplen-truncated capture can still contain complete headers.
    header = struct.pack(">IHHIIII", 0xA1B23C4D, 2, 4, 0, 0, 65535, 1)
    ether = Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02")
    frames = [
        bytes(ether / ARP(psrc=CLIENT, pdst=SERVICE)),
        bytes(ether / IP(src=CLIENT, dst=SERVICE) / TCP(dport=443, flags="S")),
    ]
    records = [
        struct.pack(">IIII", EPOCH, i + 1, len(pkt), len(pkt) + 8) + pkt
        for i, pkt in enumerate(frames)
    ]
    capture = _b64(header + b"".join(records))
    entry = (await call("read_capture", capture_b64=capture, offset=1, limit=1))["packets"][0]
    assert (entry["number"], entry["time_ns"], entry["tcp"]["flags"]) == (2, EPOCH * 10**9 + 2, "S")
    assert entry["wire_bytes"] == entry["captured_bytes"] + 8
    selected = await call("filter_capture", capture_b64=capture, layer="tcp", host=CLIENT, port=443)
    assert b64decode(selected) == header + records[1]
    arp = (await call("read_capture", capture_b64=capture, layer="ARP"))["packets"][0]["arp"]
    assert (arp["psrc"], arp["pdst"]) == (CLIENT, SERVICE)


@pytest.mark.anyio
async def test_capture_rejects_invalid_inputs_without_returning_partial_results(call):
    good = b64decode(service_incident())
    for data in (
        good[:-1],
        good + b"\x00",
        b"invalid header",
        good[:24] + struct.pack("<IIII", 1, 0, 5, 2) + bytes(5),
    ):
        with pytest.raises(ValueError, match="(?i)invalid|truncated|length"):
            await call("capture_summary", capture_b64=_b64(data))
    for fields in (
        {"capture_b64": "!!"},
        {"capture_b64": _b64(gzip.compress(bytes(MAX_BYTES + 1)))},
        {"capture_b64": service_incident(), "host": "localhost"},
        {"capture_b64": service_incident(), "start_ns": 3, "end_ns": 3},
        {"capture_b64": service_incident(), "port": 65536},
    ):
        with pytest.raises(ValueError):
            await call("read_capture", **fields)
    empty_record = struct.pack("<IIII", 1, 0, 0, 0)
    with pytest.raises(ValueError, match="4096"):
        await call(
            "capture_summary", capture_b64=_b64(good[:24] + empty_record * (MAX_PACKETS + 1))
        )


@pytest.mark.anyio
async def test_dns_correlates_retries_and_id_collisions_and_preserves_missing_evidence(call):
    def message(client, name, *, response=False, rcode=0):
        ips = (RESOLVER, client) if response else (client, RESOLVER)
        ports = (53, 50000) if response else (50000, 53)
        return (
            IP(src=ips[0], dst=ips[1])
            / UDP(sport=ports[0], dport=ports[1])
            / DNS(id=99, qr=int(response), rcode=rcode, qd=[DNSQR(qname=name)] if name else [])
        )

    data = capture_bytes(
        [
            (0, message(CLIENT, "a.example.")),
            (1, message(OTHER, "a.example.")),
            (2, message(CLIENT, "b.example.")),
            (4, message(CLIENT, "a.example.")),
            (7, message(CLIENT, "A.example.", response=True, rcode=3)),
            (8, message(OTHER, "", response=True, rcode=2)),
            (9, message(CLIENT, "unknown.example.", response=True)),
        ]
    )
    rows = await call("dns_transactions", capture_b64=_b64(data))
    assert [
        (r["client"], r["query_count"], r["status"], r["rcode"], r["latency_ms"]) for r in rows
    ] == [
        (CLIENT, 2, "answered", "NXDOMAIN", 7.0),
        (OTHER, 1, "answered", "SERVFAIL", 7.0),
        (CLIENT, 1, "unanswered", None, None),
        (CLIENT, 0, "response_only", "NOERROR", None),
    ]


@pytest.mark.anyio
async def test_tcp_correlates_ack_numbers_including_wrap_and_reused_connection_tuple(call):
    def segment(flags, seq, ack=0, *, server=False):
        src, dst, sport, dport = (
            (SERVICE, CLIENT, 443, 49000) if server else (CLIENT, SERVICE, 49000, 443)
        )
        return IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags=flags, seq=seq, ack=ack)

    data = capture_bytes(
        [
            (0, segment("S", 0xFFFFFFFF)),
            (2, segment("S", 0xFFFFFFFF)),
            (3, segment("SA", 200, 18, server=True)),
            (10, segment("SA", 200, 0, server=True)),
            (12, segment("A", 0, 99)),
            (15, segment("A", 0, 201)),
            (20, segment("S", 30)),
            (25, segment("RA", 0, 0, server=True)),
            (30, segment("S", 40)),
            (35, segment("SA", 500, 41, server=True)),
        ]
    )
    rows = await call("tcp_handshakes", capture_b64=_b64(data))
    assert [(r["status"], r["syn_count"], r["syn_ack_ms"], r["handshake_ms"]) for r in rows] == [
        ("established", 2, 10.0, 15.0),
        ("syn_only", 1, None, None),
        ("syn_ack_seen", 1, 5.0, None),
    ]


@pytest.mark.anyio
async def test_layer_and_local_routing_actions_use_typed_arguments(call, monkeypatch):
    tcp = next(row for row in await call("layer_fields", name="tcp") if row["layer"] == "TCP")
    assert {"flags", "seq", "ack", "window"} <= set(tcp["fields"])
    with pytest.raises(ValueError, match="Unknown header field"):
        await call("read_capture", capture_b64=service_incident(), fields=["TCP.missing"])
    with pytest.raises(ValueError):
        await call("route_lookup", destination="example.org")

    device = SimpleNamespace(
        name="uplink", index=7, mac="02:00:00:00:00:01", ips={4: [CLIENT], 6: []}
    )
    provider = SimpleNamespace(load=lambda: {"uplink": device})
    monkeypatch.setattr(scapy_actions.conf.ifaces, "providers", {"fixture": provider})
    assert await call("interfaces") == [
        {"name": "uplink", "index": 7, "mac": device.mac, "ipv4": [CLIENT], "ipv6": []}
    ]
    monkeypatch.setattr(
        scapy_actions, "read_routes", lambda: [(0, 0, "192.0.2.1", "uplink", CLIENT, 4)]
    )
    monkeypatch.setattr(
        scapy_actions,
        "read_routes6",
        lambda: [("2001:db8::", 64, "::", "uplink", ["2001:db8::10"], 8)],
    )
    routes = await call("route_table")
    assert [r["network"] for r in routes] == ["0.0.0.0/0", "2001:db8::/64"]
    route = await call("route_lookup", destination="127.0.0.1")
    assert route["destination"] == "127.0.0.1" and route["has_source"]
