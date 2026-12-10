"""Opt-in test of the installed local model and the public CLI."""

import json
import os
import subprocess
import sys

import pytest
from fastmcp import Client
from fastmcp_tasks import call_tool_task
from mcp_types import LATEST_PROTOCOL_VERSION

pytestmark = pytest.mark.skipif(
    os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner"
)


def test_plan_review_and_execute_with_local_model(http_mcp_url):
    process = subprocess.run(
        [sys.executable, "-m", "crew", "plan", "-", "--execute", "--mcp-url", http_mcp_url],
        input=(
            "Create two independent behavior trees. The first uses echo to return "
            'the exact string "hello from crew". The second uses add to compute '
            "19 + 23. Include one tree for each objective in that order."
        ),
        capture_output=True,
        text=True,
        timeout=360,
        check=False,
    )
    assert process.returncode == 0, process.stderr or process.stdout

    result = json.loads(process.stdout)
    assert len(result["trees"]) == 2
    assert [review["matches"] for review in result["reviews"]] == [True, True]
    assert [item["result"]["output"] for item in result["execution"]] == ["hello from crew", 42]
    assert all(item["result"]["status"] == "success" for item in result["execution"])
    task_ids = [item["task_id"] for item in result["execution"]]
    assert all(task_ids) and len(set(task_ids)) == 2


@pytest.mark.anyio
async def test_live_plan_uses_a_fallback_for_an_unapproved_draft(http_mcp_url):
    plan = (
        "Help me prepare the newsletter. If approved is true, return the newsletter draft "
        "exactly as written and save it as release_copy. Otherwise return the words "
        '"Needs editorial review" and save that as review_note. Keep the approval check '
        "and both alternatives in one tree so I can rerun it for future drafts."
    )
    draft = "Our December newsletter is ready."
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION, timeout=180) as mcp:
        reply = await mcp.call_tool(
            "formulate", {"plan": plan, "inputs": {"approved": True, "draft": draft}}
        )
        proposal = reply.structured_content
        assert proposal["status"] == "ready", proposal
        (review,) = proposal["reviews"]
        assert review["matches"]
        (candidate,) = proposal["trees"]
        tree = candidate["tree"]
        assert tree["type"] == "selector"

        for approved, expected in (
            (True, {"release_copy": draft}),
            (False, {"review_note": "Needs editorial review"}),
        ):
            task = await call_tool_task(
                mcp, "execute", {"tree": tree, "inputs": {"approved": approved, "draft": draft}}
            )
            result = (await task.result()).structured_content
            assert result["status"] == "success"
            assert result["outputs"] == expected


@pytest.mark.anyio
async def test_live_model_asks_for_the_missing_goal(http_mcp_url):
    async with Client(http_mcp_url, mode=LATEST_PROTOCOL_VERSION, timeout=180) as mcp:
        reply = await mcp.call_tool("formulate", {"plan": "Could you take care of that for me?"})
    result = reply.structured_content
    assert result["status"] == "needs_input", result
    assert "?" in result["summary"]
    assert result["trees"] == result["reviews"] == []
