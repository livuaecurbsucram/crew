"""Exercise channel traffic alongside external action invocations."""

import asyncio
import json

import pytest
from fastmcp import Client
from fastmcp.utilities.tests import run_server_async
from fastmcp_tasks import call_tool_task
from mcp_types import LATEST_PROTOCOL_VERSION
from test_provider_websocket import ACTIONS, OneVector, read, register, tree
from websockets.asyncio.client import connect

from crew.provider import ProviderClient, ProviderProtocolError, provider_websocket_url
from crew.server import create_server


@pytest.mark.anyio
async def test_provider_channel_requests_work_without_serving_actions():
    server = create_server(embedder=OneVector(), registration_token="admission")
    async with run_server_async(server, transport="streamable-http") as url:
        async with ProviderClient(url, ACTIONS, registration_token="admission") as provider:
            async with asyncio.timeout(5):
                with pytest.raises(ProviderProtocolError, match="channel"):
                    await provider.channel_send("invalid name", None)

                waiting = asyncio.create_task(
                    provider.channel_receive("messages", timeout_seconds=60)
                )
                await asyncio.sleep(0)
                first = await provider.channel_send("messages", None)
                second = await provider.channel_send("messages", {"text": "hello"})
                assert await waiting == first
                assert first == {"id": first["id"], "channel": "messages", "value": None}
                assert await provider.channel_receive("messages", timeout_seconds=0) == second
                assert second["id"] != first["id"]
                assert await provider.channel_receive("messages", timeout_seconds=0) is None
                assert await provider.channel_receive("messages", timeout_seconds=0.01) is None


@pytest.mark.anyio
async def test_invocation_handler_and_behavior_trees_share_channels():
    server = create_server(embedder=OneVector())
    waiting = asyncio.Event()

    async with run_server_async(server, transport="streamable-http") as url:
        async with (
            Client(url, mode=LATEST_PROTOCOL_VERSION) as mcp,
            ProviderClient(url, ACTIONS) as provider,
        ):

            async def handle(job):
                waiting.set()
                message = await provider.channel_receive("incoming", timeout_seconds=60)
                text = message["value"] + job.input["text"]
                await provider.channel_send("completed", text)
                return text

            serve = asyncio.create_task(provider.serve(handle))
            try:
                async with asyncio.timeout(5):
                    task = await call_tool_task(mcp, "execute", {"tree": tree("world")})
                    await waiting.wait()
                    writer = await call_tool_task(
                        mcp,
                        "execute",
                        {
                            "tree": {
                                "type": "action",
                                "name": "channel_send",
                                "args": {"channel": "incoming", "value": "hello "},
                            }
                        },
                    )
                    assert (await writer.result()).structured_content["status"] == "success"
                    result = (await task.result()).structured_content
                    assert result["output"] == "hello world"
                    reader = await call_tool_task(
                        mcp,
                        "execute",
                        {
                            "tree": {
                                "type": "action",
                                "name": "channel_receive",
                                "args": {"channel": "completed", "timeout_seconds": 0},
                            }
                        },
                    )
                    delivered = (await reader.result()).structured_content
                    assert delivered["output"]["value"] == result["output"]
            finally:
                serve.cancel()
                await asyncio.gather(serve, return_exceptions=True)


@pytest.mark.anyio
async def test_cancelled_receive_does_not_consume_the_next_message():
    server = create_server(embedder=OneVector())
    async with run_server_async(server, transport="streamable-http") as url:
        async with ProviderClient(url, ACTIONS) as provider:
            async with asyncio.timeout(5):
                waiting = asyncio.create_task(
                    provider.channel_receive("messages", timeout_seconds=60)
                )
                await asyncio.sleep(0)
                assert await provider.channel_receive("barrier", timeout_seconds=0) is None
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting

                sent = await provider.channel_send("messages", "still queued")
                assert await provider.channel_receive("messages", timeout_seconds=0) == sent


@pytest.mark.anyio
async def test_disconnect_finishes_a_pending_channel_request():
    server = create_server(embedder=OneVector())
    async with run_server_async(server, transport="streamable-http") as url:
        async with asyncio.timeout(5):
            async with ProviderClient(url, ACTIONS) as provider:
                waiting = asyncio.create_task(
                    provider.channel_receive("messages", timeout_seconds=60)
                )
                await asyncio.sleep(0)
                assert await provider.channel_receive("barrier", timeout_seconds=0) is None

            with pytest.raises(ProviderProtocolError, match="closed"):
                await waiting


@pytest.mark.anyio
async def test_wire_channel_validation_errors_keep_their_request_id():
    server = create_server(embedder=OneVector())
    async with run_server_async(server, transport="streamable-http") as url:
        async with connect(provider_websocket_url(url)) as socket:
            await register(socket)
            await socket.send(
                json.dumps(
                    {
                        "type": "channel_receive",
                        "request_id": "invalid-timeout",
                        "channel": "inbox",
                        "timeout_seconds": -1,
                    }
                )
            )
            invalid = await read(socket)
            assert (invalid["type"], invalid["request_id"], invalid["code"]) == (
                "error",
                "invalid-timeout",
                422,
            )

            await socket.send(
                json.dumps(
                    {
                        "type": "channel_receive",
                        "request_id": "empty-inbox",
                        "channel": "inbox",
                        "timeout_seconds": 0,
                    }
                )
            )
            assert await read(socket) == {
                "type": "channel_result",
                "request_id": "empty-inbox",
                "message": None,
            }
