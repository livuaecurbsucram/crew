import asyncio

import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from fastmcp_tasks import call_tool_task
from mcp.shared.exceptions import MCPError
from mcp_types import LATEST_PROTOCOL_VERSION
from pydantic import BaseModel

from crew.registry import ActionRegistry
from crew.server import create_server


class TextArgs(BaseModel):
    text: str


@pytest.mark.anyio
async def test_mcp_search_exposes_ranked_actions_and_schema():
    registry = ActionRegistry()

    async def echo(args: TextArgs) -> str:
        return args.text

    registry.register("plain", "Repeat text.", TextArgs, echo)
    registry.register("normalize", "Normalize whitespace in text.", TextArgs, echo)

    async with Client(create_server(registry)) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
        assert set(tools) == {"search", "formulate", "execute"}
        assert tools["execute"].input_schema["properties"]["tree"]["type"] == "object"

        result = await client.call_tool("search", {"query": "normalize whitespace"})
        best_match = result.structured_content["result"][0]
        assert best_match["name"] == "normalize"
        assert best_match["arguments"]["properties"]["text"]["type"] == "string"

        limited = await client.call_tool("search", {"query": "text", "limit": 1})
        assert len(limited.structured_content["result"]) == 1


@pytest.mark.anyio
async def test_mcp_execute_returns_trackable_task_and_structured_result():
    started = asyncio.Event()
    release = asyncio.Event()
    registry = ActionRegistry()

    async def gated_echo(args: TextArgs) -> str:
        started.set()
        await release.wait()
        return args.text

    registry.register("echo", "Echo text.", TextArgs, gated_echo)
    tree = {"type": "action", "name": "echo", "args": {"text": "finished"}}

    async with Client(create_server(registry)) as client:
        task = await call_tool_task(client, "execute", {"tree": tree})
        assert task.task_id
        try:
            await asyncio.wait_for(started.wait(), 10)
            assert (await task.status()).status == "working"
        finally:
            release.set()

        assert (await task.wait(timeout=10)).status == "completed"
        result = await task.result()
        assert result.structured_content["status"] == "success"
        assert result.structured_content["output"] == "finished"


@pytest.mark.anyio
async def test_mcp_execute_rejects_invalid_tree_before_starting_a_task():
    recorded = []
    registry = ActionRegistry()

    async def record(args: TextArgs) -> None:
        recorded.append(args.text)

    registry.register("record", "Record text.", TextArgs, record)
    tree = {
        "type": "sequence",
        "children": [
            {"type": "action", "name": "record", "args": {"text": "side effect"}},
            {"type": "action", "name": "missing_action"},
        ],
    }

    async with Client(create_server(registry)) as client:
        with pytest.raises(ToolError, match="did not run as a task"):
            await call_tool_task(client, "execute", {"tree": tree})
        assert recorded == []


@pytest.mark.anyio
async def test_mcp_execute_requires_task_capability():
    tree = {"type": "action", "name": "echo", "args": {"text": "test"}}

    async with Client(create_server(), mode="legacy") as client:
        assert await client.list_tools()
        with pytest.raises(MCPError, match="requires the tasks extension") as error:
            await client.call_tool("execute", {"tree": tree})
        assert error.value.code == -32021


@pytest.mark.anyio
async def test_mcp_execute_cancels_running_leaf():
    started = asyncio.Event()
    stopped = asyncio.Event()
    registry = ActionRegistry()

    async def pause(_args: TextArgs) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    registry.register("pause", "Wait indefinitely.", TextArgs, pause)
    tree = {"type": "action", "name": "pause", "args": {"text": "wait"}}

    async with Client(create_server(registry)) as client:
        task = await call_tool_task(client, "execute", {"tree": tree})
        await asyncio.wait_for(started.wait(), 10)
        await task.cancel()
        assert (await task.wait(timeout=10)).status == "cancelled"
        await asyncio.wait_for(stopped.wait(), 10)
        with pytest.raises(ToolError, match="was cancelled"):
            await task.result()


@pytest.mark.anyio
async def test_crew_module_serves_streamable_http_mcp(http_mcp_url):
    transport = StreamableHttpTransport(http_mcp_url)
    tree = {
        "type": "parallel",
        "children": [
            {"type": "action", "name": "add", "args": {"left": 19, "right": 23}},
            {"type": "action", "name": "echo", "args": {"text": "via HTTP"}},
        ],
    }

    async with Client(transport, mode=LATEST_PROTOCOL_VERSION, timeout=10) as client:
        async with client.listen(tools_list_changed=True) as subscription:
            assert subscription.honored.tools_list_changed is True
            tools = await client.list_tools()
            assert {tool.name for tool in tools} == {"search", "formulate", "execute"}

        search = await client.call_tool("search", {"query": "add integers", "limit": 1})
        assert search.structured_content["result"][0]["name"] == "add"

        task = await call_tool_task(client, "execute", {"tree": tree})
        assert task.task_id and task.create_result.status == "working"
        final_status = await task.wait(timeout=10)
        assert final_status.task_id == task.task_id
        assert final_status.status == "completed"
        result = (await task.result()).structured_content
        assert result["status"] == "success"
        assert [child["output"] for child in result["children"]] == [42, "via HTTP"]
