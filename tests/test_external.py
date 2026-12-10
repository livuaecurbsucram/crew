import asyncio
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import httpx
import pytest
from fastmcp import Client
from fastmcp.utilities.tests import run_server_async
from fastmcp_tasks import call_tool_task
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from mcp_types import LATEST_PROTOCOL_VERSION

from crew.server import create_server


class EmbedderStub:
    dimension = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text):
        return (await self.embed([text]))[0]


def spec(name):
    return {
        "name": name,
        "description": "Reverse a string",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        "output_schema": {"type": "string"},
    }


async def register(http, name, *, secret="register-test"):
    response = await http.post(
        "/api/v1/providers",
        json={"actions": [spec(name)]},
        headers={"Authorization": f"Bearer {secret}"},
    )
    assert response.status_code == 201, response.text
    provider = response.json()
    return f"/api/v1/providers/{provider['provider_id']}", {
        "Authorization": f"Bearer {provider['token']}"
    }


async def claim(http, provider, headers):
    async with asyncio.timeout(5):
        while True:
            response = await http.post(f"{provider}/claim", headers=headers)
            assert response.status_code == 200, response.text
            if invocation := response.json()["invocation"]:
                return invocation
            await asyncio.sleep(0.01)


@pytest.mark.anyio
async def test_authenticated_provider_exchange_and_stategraph():
    server = create_server(embedder=EmbedderStub(), registration_token="register-test")
    async with run_server_async(server, transport="streamable-http") as url:
        async with (
            httpx.AsyncClient(base_url=url.removesuffix("/mcp")) as http,
            Client(url, mode=LATEST_PROTOCOL_VERSION) as mcp,
        ):
            rejected = await http.post("/api/v1/providers", json={"actions": [spec("reverse")]})
            assert rejected.status_code == 401
            provider, headers = await register(http, "reverse")
            other, other_headers = await register(http, "second_reverse")
            forbidden = await http.post(f"{provider}/claim", headers=other_headers)
            assert forbidden.status_code == 401
            conflict = await http.post(
                "/api/v1/providers",
                json={"actions": [spec("reverse")]},
                headers={"Authorization": "Bearer register-test"},
            )
            assert conflict.status_code == 409

            search = await mcp.call_tool("search", {"query": "Reverse a string"})
            assert search.structured_content["result"][0]["name"] == "reverse"
            tree = {
                "type": "sequence",
                "children": [
                    {
                        "type": "action",
                        "name": "reverse",
                        "args": {"text": {"$input": "phrase"}},
                        "save_as": "reversed_text",
                    },
                    {
                        "type": "action",
                        "name": "echo",
                        "args": {"text": {"$output": "reversed_text"}},
                        "save_as": "echoed",
                    },
                ],
            }
            task = await call_tool_task(
                mcp, "execute", {"tree": tree, "inputs": {"phrase": "Crew"}}
            )
            invocation = await claim(http, provider, headers)
            assert {**invocation, "id": None} == {
                "id": None,
                "action": "reverse",
                "input": {"text": "Crew"},
            }
            endpoint = f"{provider}/invocations/{invocation['id']}/result"
            cross_account = f"{other}/invocations/{invocation['id']}/result"
            response = await http.post(
                cross_account, headers=other_headers, json={"output": "werC"}
            )
            assert response.status_code == 404
            invalid = await http.post(endpoint, headers=headers, json={"output": 123})
            assert invalid.status_code == 422
            posted = await http.post(endpoint, headers=headers, json={"output": "werC"})
            assert posted.status_code == 204
            duplicate = await http.post(endpoint, headers=headers, json={"output": "other"})
            assert duplicate.status_code == 409

            result = (await task.result()).structured_content
            assert result["status"] == "success"
            assert result["outputs"] == {"reversed_text": "werC", "echoed": "werC"}


@pytest.mark.anyio
async def test_failed_and_cancelled_external_invocations():
    server = create_server(embedder=EmbedderStub(), registration_token="register-test")
    async with run_server_async(server, transport="streamable-http") as url:
        async with (
            httpx.AsyncClient(base_url=url.removesuffix("/mcp")) as http,
            Client(url, mode=LATEST_PROTOCOL_VERSION) as mcp,
        ):
            provider, headers = await register(http, "reverse")
            tree = {"type": "action", "name": "reverse", "args": {"text": "Crew"}}
            task = await call_tool_task(mcp, "execute", {"tree": tree})
            invocation = await claim(http, provider, headers)
            path = f"{provider}/invocations/{invocation['id']}/result"
            response = await http.post(path, headers=headers, json={"error": "cannot process"})
            assert response.status_code == 204
            result = (await task.result()).structured_content
            assert result["status"] == "failure"
            assert "cannot process" in result["error"]

            task = await call_tool_task(mcp, "execute", {"tree": tree})
            invocation = await claim(http, provider, headers)
            state_path = f"{provider}/invocations/{invocation['id']}"
            state = await http.get(state_path, headers=headers)
            assert state.json() == {"status": "running"}
            assert (await http.get(state_path)).status_code == 401
            await task.cancel()
            assert (await task.wait()).status == "cancelled"
            async with asyncio.timeout(5):
                while True:
                    state = await http.get(state_path, headers=headers)
                    assert state.status_code == 200, state.text
                    if state.json() == {"status": "cancelled"}:
                        break
                    await asyncio.sleep(0.01)
            response = await http.post(
                f"{state_path}/result", headers=headers, json={"output": "late"}
            )
            assert response.status_code == 409


@pytest.mark.anyio
async def test_invoice_example_runs_as_a_separate_service(monkeypatch):
    monkeypatch.delenv("CREW_REGISTRATION_TOKEN", raising=False)
    monkeypatch.delenv("CREW_INVOICE_PROVIDER_TOKEN", raising=False)
    server = create_server(embedder=EmbedderStub())
    example = Path(__file__).resolve().parents[1] / "examples" / "invoice_service.py"
    async with run_server_async(server, transport="streamable-http") as url:
        worker = await asyncio.create_subprocess_exec(
            sys.executable,
            str(example),
            "--url",
            url.removesuffix("/mcp"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            ready = await asyncio.wait_for(worker.stdout.readline(), 10)
            assert ready == b"Registered invoice_total and render_invoice\n"
            tree = {
                "type": "sequence",
                "children": [
                    {
                        "type": "action",
                        "name": "invoice_total",
                        "args": {"quantity": {"$input": "quantity"}, "unit_cents": 400},
                        "save_as": "total",
                    },
                    {
                        "type": "action",
                        "name": "render_invoice",
                        "args": {"reference": "INV-10", "total_cents": {"$output": "total"}},
                        "save_as": "invoice",
                    },
                ],
            }
            async with Client(url, mode=LATEST_PROTOCOL_VERSION) as mcp:
                task = await call_tool_task(
                    mcp, "execute", {"tree": tree, "inputs": {"quantity": 3}}
                )
                assert (await task.wait(timeout=10)).status == "completed"
                result = (await task.result()).structured_content
                assert result["outputs"] == {"total": 1200, "invoice": "Invoice INV-10: USD 12.00"}
        finally:
            if worker.returncode is None:
                with suppress(ProcessLookupError):
                    worker.terminate()
                await worker.wait()


@pytest.mark.anyio
async def test_formulate_returns_clarification_over_frontend_mcp():
    async def ask_for_input(_messages):
        return AIMessage(content='{"question":"What amount should I use for the invoice?"}')

    server = create_server(embedder=EmbedderStub(), planning_model=RunnableLambda(ask_for_input))
    async with run_server_async(server, transport="streamable-http") as url:
        async with Client(url, mode="legacy") as mcp:
            response = await mcp.call_tool("formulate", {"plan": "Prepare an invoice"})
    assert response.structured_content["status"] == "needs_input"
    assert response.structured_content["summary"] == "What amount should I use for the invoice?"
    assert response.structured_content["trees"] == []


@pytest.mark.anyio
async def test_provider_can_retry_registration_with_same_token_and_catalog():
    server = create_server(embedder=EmbedderStub())
    async with run_server_async(server, transport="streamable-http") as url:
        async with httpx.AsyncClient(base_url=url.removesuffix("/mcp")) as http:
            request = {"actions": [spec("reverse")], "provider_token": "test-token-" + "a" * 32}
            first, second = await asyncio.gather(
                http.post("/api/v1/providers", json=request),
                http.post("/api/v1/providers", json=request),
            )
            assert {first.status_code, second.status_code} == {200, 201}
            assert first.json() == second.json()
            conflict = await http.post(
                "/api/v1/providers", json={**request, "actions": [spec("new_action")]}
            )
            assert conflict.status_code == 409
