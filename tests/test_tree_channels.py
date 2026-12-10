"""Exercise named channel handoffs between independently started MCP tasks."""

import asyncio
import os

import pytest
from fastmcp import Client
from fastmcp_tasks import call_tool_task
from mcp_types import LATEST_PROTOCOL_VERSION

from crew.planning.syntax import TREE_SYNTAX_GUIDE
from crew.server import create_server


@pytest.mark.anyio
async def test_two_independent_tasks_exchange_one_channel_message():
    async with Client(create_server(), mode=LATEST_PROTOCOL_VERSION) as mcp:
        reader = await call_tool_task(
            mcp,
            "execute",
            {
                "tree": {
                    "type": "action",
                    "name": "channel_receive",
                    "args": {"channel": "drafts", "timeout_seconds": 5},
                    "save_as": "received",
                }
            },
        )
        assert (await reader.status()).status == "working"
        writer = await call_tool_task(
            mcp,
            "execute",
            {
                "tree": {
                    "type": "action",
                    "name": "channel_send",
                    "args": {"channel": "drafts", "value": {"$input": "draft"}},
                    "save_as": "sent",
                },
                "inputs": {"draft": {"content": "A draft to review", "revision": 2}},
            },
        )
        assert reader.task_id != writer.task_id
        inbound, outbound = await asyncio.wait_for(
            asyncio.gather(reader.result(), writer.result()), 10
        )
        assert inbound.structured_content["status"] == "success"
        assert outbound.structured_content["status"] == "success"
        envelope = inbound.structured_content["outputs"]["received"]
        assert envelope == outbound.structured_content["outputs"]["sent"]
        assert envelope["channel"] == "drafts"
        assert envelope["value"] == {"content": "A draft to review", "revision": 2}


@pytest.mark.anyio
async def test_behavior_tree_guide_is_readable_by_mcp_clients():
    async with Client(create_server(), mode=LATEST_PROTOCOL_VERSION) as mcp:
        (guide,) = await mcp.read_resource("crew://behavior-tree-syntax")
    assert guide.text == TREE_SYNTAX_GUIDE
    assert all(
        name in guide.text for name in ("sequence", "selector", "parallel", "channel_receive")
    )


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
async def test_live_model_formulates_independent_sender_and_receiver(http_mcp_url):
    plan = (
        "Make two separately executable trees that use the editorial-drafts channel. "
        "In the sender tree, echo the supplied draft from the execution input draft and "
        "name the echo output prepared. Then send prepared to the editorial-drafts channel "
        "and save the sent message as posted. In the receiver tree, wait up to 15 seconds "
        "for one message on that same channel and save the whole message as delivered. "
        "Return the two roots separately so I can start the receiver first."
    )
    draft = "Review the summary before sharing."
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION, timeout=180) as mcp:
        reply = await mcp.call_tool("formulate", {"plan": plan, "inputs": {"draft": draft}})
        proposal = reply.structured_content
        assert proposal["status"] == "ready", proposal
        assert len(proposal["reviews"]) == len(proposal["trees"]) == 2
        assert all(review["matches"] for review in proposal["reviews"])

        roots = {entry["tree"]["type"]: entry["tree"] for entry in proposal["trees"]}
        writer = roots["sequence"]
        reader = roots["action"]
        assert [child["name"] for child in writer["children"]] == ["echo", "channel_send"]
        assert writer["children"][1]["args"] == {
            "channel": "editorial-drafts",
            "value": {"$output": "prepared"},
        }
        assert reader["name"] == "channel_receive"
        assert reader["args"] == {"channel": "editorial-drafts", "timeout_seconds": 15}

        receiving = await call_tool_task(mcp, "execute", {"tree": reader})
        sending = await call_tool_task(
            mcp, "execute", {"tree": writer, "inputs": proposal["inputs"]}
        )
        received, sent = await asyncio.wait_for(
            asyncio.gather(receiving.result(), sending.result()), 20
        )
        assert received.structured_content["status"] == "success"
        assert sent.structured_content["status"] == "success"
        envelope = received.structured_content["outputs"]["delivered"]
        assert envelope == sent.structured_content["outputs"]["posted"]
        assert envelope["value"] == draft
