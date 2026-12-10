import hmac
import json

import httpx
import pytest
from fastmcp.utilities.tests import run_server_async
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from crew.openwebui import create_chat_app
from crew.server import create_server


def chat_request(prompt, *, stream=False):
    return {"model": "crew", "messages": [{"role": "user", "content": prompt}], "stream": stream}


@pytest.mark.anyio
async def test_chat_formulates_over_mcp_and_runs_only_in_the_approved_conversation():
    calls = []
    tree = {
        "type": "action",
        "name": "add",
        "args": {"left": {"$input": "left"}, "right": 23},
        "save_as": "sum",
    }

    async def model(messages):
        request = json.loads(messages[-1].text)
        if "plan" in request:
            calls.append(request)
            response = {
                "assignments": [{"objective": "Add left and 23", "intents": ["add two integers"]}]
            }
        else:
            response = tree
        return AIMessage(content=json.dumps(response))

    async def review(_trees):
        return [{"matches": True, "explanation": "Adds the supplied values."}]

    token = "test-only-token"
    key = hmac.digest(token.encode(), b"crew-openwebui", "sha256").hex()
    headers = {
        "Authorization": f"Bearer {key}",
        "X-OpenWebUI-User-Id": "operator",
        "X-OpenWebUI-Chat-Id": "chat",
    }
    server = create_server(planning_model=RunnableLambda(model), reviewer=review)
    async with run_server_async(server, transport="streamable-http") as url:
        app = create_chat_app(url, control_token=token)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://crew-chat", headers=headers
        ) as chat:
            models = await chat.get("/v1/models")
            assert models.json()["data"][0]["id"] == "crew"
            unauthorized = await chat.get("/v1/models", headers={"Authorization": "Bearer bad"})
            assert unauthorized.status_code == 401

            request = chat_request('Formulate a crew to add left and 23.\nInputs: {"left": 19}')
            proposal = await chat.post("/v1/chat/completions", json=request)
            content = proposal.json()["choices"][0]["message"]["content"]
            assert "Run this crew" in content
            assert "Started Crew tasks" not in content
            assert calls == [{"plan": "add left and 23.", "input_names": ["left"]}]

            request = chat_request("Run this crew", stream=True)
            wrong_chat = await chat.post(
                "/v1/chat/completions", json=request, headers={"X-OpenWebUI-Chat-Id": "different"}
            )
            assert "review its proposal" in wrong_chat.text

            outcome = await chat.post("/v1/chat/completions", json=request)
            assert outcome.status_code == 200
            assert outcome.headers["Content-Type"].startswith("text/event-stream")
            messages = [
                json.loads(line.removeprefix("data: "))
                for line in outcome.text.splitlines()
                if line.startswith("data: {")
            ]
            text = "".join(item["choices"][0]["delta"].get("content", "") for item in messages)
            assert "Started Crew tasks" in text
            assert '"sum": 42' in text
            duplicate = await chat.post("/v1/chat/completions", json=request)
            assert "already been submitted" in duplicate.text


@pytest.mark.anyio
async def test_non_admin_cannot_forward_control_commands():
    token = "test-only-token"
    key = hmac.digest(token.encode(), b"crew-openwebui", "sha256").hex()
    app = create_chat_app("http://127.0.0.1:1/mcp", control_token=token)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://crew-chat"
    ) as chat:
        result = await chat.post(
            "/v1/chat/completions",
            json=chat_request("Stop all trees"),
            headers={
                "Authorization": f"Bearer {key}",
                "X-OpenWebUI-User-Role": "user",
                "X-OpenWebUI-User-Id": "operator",
                "X-OpenWebUI-Chat-Id": "chat",
            },
        )
    assert "requires an Open WebUI admin" in result.json()["choices"][0]["message"]["content"]
