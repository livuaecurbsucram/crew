"""Check request-scoped operator access and cancellation across providers."""

import asyncio

import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import run_server_async
from fastmcp_tasks import call_tool_task

from crew.provider import ProviderClient
from crew.server import create_server


class Embedder:
    dimension = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text):
        return (await self.embed([text]))[0]


def catalog(name):
    return [
        {
            "name": name,
            "description": "Hold a tree open until its provider receives cancellation.",
            "input_schema": {"type": "object", "additionalProperties": False},
        }
    ]


CONTROL = {"list_running_trees", "stop_trees", "save_tree", "get_saved_tree"}


@pytest.mark.anyio
async def test_operator_tools_require_the_request_header_to_discover_or_call():
    server = create_server(embedder=Embedder(), control_token="test-operator")
    async with run_server_async(server, transport="streamable-http") as url:
        for headers in ({}, {"Crew-Control": "incorrect"}):
            async with Client(StreamableHttpTransport(url, headers=headers)) as client:
                assert CONTROL.isdisjoint(tool.name for tool in await client.list_tools())
                with pytest.raises(ToolError):
                    await client.call_tool("stop_trees", {})
        transport = StreamableHttpTransport(url, headers={"Crew-Control": "test-operator"})
        async with Client(transport) as client:
            assert CONTROL <= {tool.name for tool in await client.list_tools()}
            assert (await client.call_tool("list_running_trees", {})).structured_content == {
                "result": []
            }


@pytest.mark.anyio
async def test_control_stops_selected_then_all_provider_jobs():
    started: asyncio.Queue[str] = asyncio.Queue()
    stopped: asyncio.Queue[str] = asyncio.Queue()

    async def handler(invocation):
        started.put_nowait(invocation.action)
        try:
            await asyncio.Future()
        finally:
            stopped.put_nowait(invocation.action)

    server = create_server(embedder=Embedder(), control_token="test-operator")
    async with run_server_async(server, transport="streamable-http") as url:
        transport = StreamableHttpTransport(url, headers={"Crew-Control": "test-operator"})
        async with (
            ProviderClient(url, catalog("hold_left")) as left,
            ProviderClient(url, catalog("hold_right")) as right,
            Client(url, mode="2026-07-28") as controller,
            Client(transport, mode="2026-07-28") as operator,
        ):
            providers = [
                asyncio.create_task(left.serve(handler)),
                asyncio.create_task(right.serve(handler)),
            ]
            try:
                async with asyncio.timeout(12):
                    tasks = {
                        name: await call_tool_task(
                            controller, "execute", {"tree": {"type": "action", "name": name}}
                        )
                        for name in ("hold_left", "hold_right")
                    }
                    assert {await started.get(), await started.get()} == tasks.keys()
                    live = (await operator.call_tool("list_running_trees", {})).structured_content
                    ids = {entry["tree"]["name"]: entry["run_id"] for entry in live["result"]}
                    assert ids == {name: task.task_id for name, task in tasks.items()}

                    left_id = ids["hold_left"]
                    response = await operator.call_tool("stop_trees", {"run_ids": [left_id]})
                    assert response.structured_content == {"result": [left_id]}
                    assert await stopped.get() == "hold_left"
                    assert (await tasks["hold_left"].wait(timeout=5)).status == "cancelled"
                    assert (await tasks["hold_right"].status()).status == "working"

                    result = await operator.call_tool("stop_trees", {})
                    assert result.structured_content == {"result": [ids["hold_right"]]}
                    assert await stopped.get() == "hold_right"
                    assert (await tasks["hold_right"].wait(timeout=5)).status == "cancelled"
                    assert (
                        await operator.call_tool("list_running_trees", {})
                    ).structured_content == {"result": []}
            finally:
                for provider in providers:
                    provider.cancel()
                await asyncio.gather(*providers, return_exceptions=True)
