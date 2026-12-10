"""Exercise the provider socket through an actual Streamable HTTP server."""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from fastmcp import Client
from fastmcp.utilities.tests import run_server_async
from fastmcp_tasks import call_tool_task
from mcp_types import LATEST_PROTOCOL_VERSION
from websockets.asyncio.client import connect

from crew.provider import ProviderClient, ProviderProtocolError, provider_websocket_url
from crew.server import create_server


class OneVector:
    dimension = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text):
        return (await self.embed([text]))[0]


ACTIONS = [
    {
        "name": "reverse_text",
        "description": "Return the input text with its characters in reverse order.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        "output_schema": {"type": "string"},
    }
]


def tree(text):
    return {"type": "action", "name": "reverse_text", "args": {"text": text}}


async def read(socket):
    return json.loads(await asyncio.wait_for(socket.recv(), 5))


async def register(socket, *, token=None):
    await socket.send(
        json.dumps(
            {"type": "register", "actions": ACTIONS, **({"provider_token": token} if token else {})}
        )
    )
    reply = await read(socket)
    assert reply["type"] == "registered", reply
    assert reply["actions"] == ["reverse_text"]
    return reply


@pytest.mark.anyio
async def test_socket_pushes_parallel_invocations_and_correlates_out_of_order_results():
    server = create_server(embedder=OneVector(), registration_token="admission")
    async with run_server_async(server, transport="streamable-http") as url:
        async with (
            connect(
                provider_websocket_url(url),
                additional_headers={"Authorization": "Bearer admission"},
            ) as socket,
            Client(url, mode=LATEST_PROTOCOL_VERSION) as mcp,
            httpx.AsyncClient(base_url=url.removesuffix("/mcp")) as http,
        ):
            provider = await register(socket)
            found = await mcp.call_tool("search", {"query": "reverse characters in a string"})
            assert found.structured_content["result"][0]["name"] == "reverse_text"

            task = await call_tool_task(
                mcp,
                "execute",
                {"tree": {"type": "parallel", "children": [tree("alpha"), tree("beta")]}},
            )
            invocations = [await read(socket), await read(socket)]
            assert {m["type"] for m in invocations} == {"invoke"}
            ids = {m["input"]["text"]: m["id"] for m in invocations}
            assert set(ids) == {"alpha", "beta"}

            path = f"/api/v1/providers/{provider['provider_id']}/claim"
            missed = await http.post(path, headers={"Authorization": f"Bearer {provider['token']}"})
            assert missed.status_code == 409

            await socket.send(json.dumps({"type": "result", "id": ids["beta"], "output": 42}))
            invalid = await read(socket)
            assert (invalid["type"], invalid["id"], invalid["code"]) == ("error", ids["beta"], 422)
            for text in ("beta", "alpha"):
                await socket.send(
                    json.dumps({"type": "result", "id": ids[text], "output": text[::-1]})
                )
                ack = await read(socket)
                assert (ack["type"], ack["id"]) == ("result_ack", ids[text])

            result = (await task.result()).structured_content
            assert result["status"] == "success"
            assert [child["output"] for child in result["children"]] == ["ahpla", "ateb"]


@pytest.mark.anyio
async def test_provider_disconnect_fails_inflight_work_and_can_reconnect_without_replay():
    server = create_server(embedder=OneVector(), invocation_timeout=60)
    provider_token = uuid4().hex
    async with run_server_async(server, transport="streamable-http") as url:
        async with Client(url, mode=LATEST_PROTOCOL_VERSION) as mcp:
            async with connect(provider_websocket_url(url)) as socket:
                original = await register(socket, token=provider_token)
                original_task = await call_tool_task(mcp, "execute", {"tree": tree("old")})
                assert (await read(socket))["input"] == {"text": "old"}

            result = (await asyncio.wait_for(original_task.result(), 5)).structured_content
            assert result["status"] == "failure"
            assert "disconnect" in result["error"].lower()

            async with connect(provider_websocket_url(url)) as socket:
                recovered = await register(socket, token=provider_token)
                assert recovered["provider_id"] == original["provider_id"]
                resumed_task = await call_tool_task(mcp, "execute", {"tree": tree("new")})
                invocation = await read(socket)
                assert invocation["input"] == {"text": "new"}
                await socket.send(
                    json.dumps({"type": "result", "id": invocation["id"], "output": "wen"})
                )
                assert (await read(socket))["type"] == "result_ack"
                assert (await resumed_task.result()).structured_content["output"] == "wen"


@pytest.mark.anyio
async def test_socket_rejects_a_second_live_connection_with_the_same_provider_token():
    server = create_server(embedder=OneVector())
    token = uuid4().hex
    async with run_server_async(server, transport="streamable-http") as url:
        async with ProviderClient(url, ACTIONS, provider_token=token):
            with pytest.raises(ProviderProtocolError, match="active WebSocket"):
                async with ProviderClient(url, ACTIONS, provider_token=token):
                    pytest.fail("The second socket should not take over an active provider")


@pytest.mark.anyio
async def test_socket_client_cancels_the_handler_when_crew_cancels_a_task():
    server = create_server(embedder=OneVector(), invocation_timeout=60)
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def handle(job):
        assert job.action == "reverse_text"
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async with run_server_async(server, transport="streamable-http") as url:
        async with Client(url, mode=LATEST_PROTOCOL_VERSION) as mcp:
            async with ProviderClient(url, ACTIONS) as provider:
                serve = asyncio.create_task(provider.serve(handle))
                try:
                    task = await call_tool_task(mcp, "execute", {"tree": tree("hold")})
                    await asyncio.wait_for(started.wait(), 5)
                    await task.cancel()
                    assert (await task.wait(timeout=5)).status == "cancelled"
                    await asyncio.wait_for(cancelled.wait(), 5)
                finally:
                    serve.cancel()
                    await asyncio.gather(serve, return_exceptions=True)


@pytest.mark.anyio
async def test_rejected_socket_registration_leaves_catalog_available_to_authorized_provider():
    server = create_server(embedder=OneVector(), registration_token="admission")
    async with run_server_async(server, transport="streamable-http") as url:
        async with connect(provider_websocket_url(url)) as socket:
            rejection = await read(socket)
            assert (rejection["type"], rejection["code"]) == ("error", 401)

        async with ProviderClient(url, ACTIONS, registration_token="admission") as provider:
            assert provider.registration["actions"] == ["reverse_text"]
