"""Verify the read-only inventory and its WebSocket provider."""

import asyncio
import os
import runpy
import socket
import subprocess
import sys
from contextlib import asynccontextmanager, suppress
from ipaddress import ip_address
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from fastmcp import Client
from fastmcp.utilities.tests import run_server_async
from fastmcp_tasks import call_tool_task
from mcp_types import LATEST_PROTOCOL_VERSION

from crew.server import create_server

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "network_inventory.py"
ACTION_OUTPUTS = {"list_local_interfaces": "interfaces", "list_local_ip_addresses": "addresses"}
INVENTORY_REQUEST = (
    "I'm documenting this machine's network setup for a handoff. Please list every interface on "
    "this host, including interfaces with no address. Separately, list the IPv4 and IPv6 addresses "
    "currently assigned to the host, along with the interface for each address. Save the first "
    "list as interfaces and the second as addresses. Use this host's current configuration."
)


class InventoryEmbedder:
    dimension = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text):
        return (await self.embed([text]))[0]


def test_inventory_lists_interfaces_and_preserves_ipv6_scope(monkeypatch):
    functions = runpy.run_path(str(EXAMPLE))
    ipv4 = SimpleNamespace(family=socket.AF_INET, address="192.0.2.5")
    ipv6 = SimpleNamespace(family=socket.AF_INET6, address="fe80::1%iface-a")
    hardware = SimpleNamespace(family=psutil.AF_LINK, address="00:00:5e:00:53:01")
    monkeypatch.setattr(psutil, "net_if_stats", lambda: {"iface-z": None, "iface-a": None})
    monkeypatch.setattr(
        psutil,
        "net_if_addrs",
        lambda: {"iface-b": [ipv4, ipv4], "iface-a": [hardware, ipv6]},
    )

    assert functions["list_local_interfaces"]() == ["iface-a", "iface-b", "iface-z"]
    assert functions["list_local_ip_addresses"]() == [
        {"interface": "iface-a", "family": "IPv6", "address": "fe80::1%iface-a"},
        {"interface": "iface-b", "family": "IPv4", "address": "192.0.2.5"},
    ]


@asynccontextmanager
async def inventory_provider(url, *, ready_timeout=10):
    worker = await asyncio.create_subprocess_exec(
        sys.executable,
        str(EXAMPLE),
        "--url",
        url,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        ready = await asyncio.wait_for(worker.stdout.readline(), ready_timeout)
        assert ready == b"Registered list_local_interfaces and list_local_ip_addresses\n"
        yield
    finally:
        if worker.returncode is None:
            with suppress(ProcessLookupError):
                worker.terminate()
            await worker.wait()


def check_inventory_outputs(outputs):
    # Report invalid records without including assigned addresses in test output.
    assert set(outputs) == set(ACTION_OUTPUTS.values())
    interfaces, addresses = outputs["interfaces"], outputs["addresses"]
    assert bool(interfaces and interfaces == sorted(set(interfaces)))
    if not addresses:
        pytest.fail("The host inventory returned no IP addresses")
    for row in addresses:
        try:
            version = ip_address(row["address"]).version
        except ValueError:
            version = None
        if row["interface"] not in interfaces or row["family"] != f"IPv{version}":
            pytest.fail("The host inventory returned an invalid address record")
    if addresses != sorted(
        addresses, key=lambda row: (row["interface"], row["family"], row["address"])
    ):
        pytest.fail("The host inventory returned addresses out of order")


@pytest.mark.anyio
async def test_inventory_provider_serves_both_actions_over_websocket(monkeypatch):
    monkeypatch.setenv("CREW_REGISTRATION_TOKEN", "inventory-test")
    monkeypatch.delenv("CREW_NETWORK_INVENTORY_PROVIDER_TOKEN", raising=False)
    server = create_server(embedder=InventoryEmbedder(), registration_token="inventory-test")
    async with (
        run_server_async(server, transport="streamable-http") as url,
        inventory_provider(url),
        Client(url, mode=LATEST_PROTOCOL_VERSION) as mcp,
    ):
        search = await mcp.call_tool("search", {"query": "local network interface addresses"})
        found = {entry["name"] for entry in search.structured_content["result"]}
        assert ACTION_OUTPUTS.keys() <= found

        tree = {
            "type": "parallel",
            "children": [
                {"type": "action", "name": name, "save_as": output}
                for name, output in ACTION_OUTPUTS.items()
            ],
        }
        task = await call_tool_task(mcp, "execute", {"tree": tree})
        assert (await task.wait(timeout=10)).status == "completed"
        result = (await task.result()).structured_content
        if result["status"] != "success":
            pytest.fail("The inventory tree did not succeed")
        check_inventory_outputs(result["outputs"])


def leaves(tree):
    if "children" in tree:
        for child in tree["children"]:
            yield from leaves(child)
    elif "child" in tree:
        yield from leaves(tree["child"])
    else:
        yield tree


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
async def test_live_chat_plans_and_executes_local_inventory(http_mcp_url):
    async with (
        inventory_provider(http_mcp_url, ready_timeout=180),
        Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION, timeout=300) as mcp,
    ):
        form = await mcp.call_tool("formulate", {"plan": INVENTORY_REQUEST})
        proposal = form.structured_content
        assert proposal["status"] == "ready", proposal
        trees = [candidate["tree"] for candidate in proposal["trees"]]
        assert len(trees) == len(proposal["reviews"])
        assert all(review["matches"] for review in proposal["reviews"])
        retrieved = {
            action["name"]
            for objective in proposal["matches"]
            for intent in objective["intents"]
            for action in intent["actions"]
        }
        assert ACTION_OUTPUTS.keys() <= retrieved

        planned_leaves = [leaf for tree in trees for leaf in leaves(tree)]
        assert len(planned_leaves) == len(ACTION_OUTPUTS), proposal["trees"]
        assert all(leaf["type"] == "action" and not leaf.get("args") for leaf in planned_leaves)
        assert {leaf["name"]: leaf.get("save_as") for leaf in planned_leaves} == ACTION_OUTPUTS

        tasks = await asyncio.gather(
            *(call_tool_task(mcp, "execute", {"tree": tree}) for tree in trees)
        )
        assert len({task.task_id for task in tasks}) == len(trees)
        outputs = {}
        for task in tasks:
            assert (await task.wait(timeout=30)).status == "completed"
            result = (await task.result()).structured_content
            if result["status"] != "success":
                pytest.fail("A planned inventory tree did not succeed")
            outputs.update(result["outputs"])
        check_inventory_outputs(outputs)
