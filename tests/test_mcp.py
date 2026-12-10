import asyncio
import sys

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from fastmcp_tasks import call_tool_task
from mcp.shared.exceptions import MCPError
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
        assert set(tools) == {"search", "execute"}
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
async def test_crew_module_serves_mcp_over_stdio():
    transport = StdioTransport(command=sys.executable, args=["-m", "crew", "serve"])
    tree = {
        "type": "parallel",
        "children": [
            {"type": "action", "name": "add", "args": {"left": 19, "right": 23}},
            {"type": "action", "name": "echo", "args": {"text": "via stdio"}},
        ],
    }

    async with Client(transport, timeout=10) as client:
        assert {tool.name for tool in await client.list_tools()} == {"search", "execute"}
        task = await call_tool_task(client, "execute", {"tree": tree})
        assert (await task.wait(timeout=10)).status == "completed"
        result = (await task.result()).structured_content
        assert result["status"] == "success"
        assert [child["output"] for child in result["children"]] == [42, "via stdio"]
