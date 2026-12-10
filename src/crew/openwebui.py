"""OpenAI-compatible chat entry point for the Crew MCP tools."""

import asyncio
import hmac
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import uuid4

import uvicorn
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from fastmcp_tasks import call_tool_task
from pydantic import BaseModel, Field, JsonValue, TypeAdapter
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from crew.formulation import FormulationResult

MODEL = "crew"
_MAX_CONVERSATIONS = 128
_LOG = logging.getLogger(__name__)
_OBJECT = TypeAdapter(dict[str, JsonValue])
_FORMULATE = re.compile(
    r"^(?:please\s+)?(?:formulate|plan|prepare|create|build)\s+(?:a\s+)?crew\s+"
    r"(?:to|for)\s+",
    re.IGNORECASE,
)
_INPUTS = re.compile(r"\n\s*inputs:\s*", re.IGNORECASE)
_RUN = re.compile(r"^(?:please\s+)?(?:run|execute|approve) (?:this|the) (?:crew|plan)[.!]?$", re.I)
_SAVE = re.compile(r"^save (?:this|the) crew as ([\w.-]+)(?:\s*\|\s*(.+))?$", re.I)
_READ = re.compile(r"^show saved tree ([\w.-]+)\s*!?$", re.I)
_STOP = re.compile(r"^stop trees? ([\w, -]+)[.!]?$", re.I)
_REVISE = re.compile(r"^revise (?:this|the) crew(?:\s+to)?\s+", re.I)


class ChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, JsonValue]] | None

    def text(self) -> str:
        if isinstance(self.content, list):
            return "\n".join(
                part["text"]
                for part in self.content
                if part.get("type") == "text" and isinstance(part.get("text"), str)
            )
        return self.content or ""


class ChatCompletion(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False


@dataclass
class Conversation:
    lock: asyncio.Lock
    request: str = ""
    proposal: FormulationResult | None = None
    approved: bool = False


def _json_block(value: JsonValue) -> str:
    return "```json\n" + json.dumps(value, indent=2, ensure_ascii=False) + "\n```"


def _object(text: str) -> dict[str, JsonValue]:
    text = text.strip()
    if match := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.I | re.S):
        text = match[1]
    return _OBJECT.validate_json(text)


def _proposal_text(result: FormulationResult) -> str:
    chunks = [result.summary]
    if result.trees:
        for index, item in enumerate(result.trees):
            chunks.append(f"**{item['objective']}**\n\n{_json_block(item['tree'])}")
            if index < len(result.reviews):
                review = result.reviews[index]
                verdict = "Passed" if review["matches"] else "Needs revision"
                chunks.append(f"Review — {verdict}. {review['explanation']}")
    if result.status == "ready":
        chunks.append("Type **Run this crew** to execute the reviewed proposal.")
    return "\n\n".join(chunks)


class CrewChat:
    def __init__(self, mcp_url: str, *, timeout: float, control_token: str | None) -> None:
        self.mcp_url = mcp_url
        self.timeout = timeout
        self.control_token = control_token
        self.conversations: OrderedDict[tuple[str, str], Conversation] = OrderedDict()

    def conversation(self, user_id: str | None, chat_id: str | None) -> Conversation:
        if not user_id or not chat_id:
            return Conversation(asyncio.Lock())
        key = user_id, chat_id
        if key in self.conversations:
            self.conversations.move_to_end(key)
            return self.conversations[key]
        if len(self.conversations) >= _MAX_CONVERSATIONS:
            for previous, conversation in self.conversations.items():
                if not conversation.lock.locked():
                    del self.conversations[previous]
                    break
            else:
                raise ValueError("Crew is busy. Try this conversation again shortly.")
        conversation = Conversation(asyncio.Lock())
        self.conversations[key] = conversation
        return conversation

    def client(self, *, control: bool = False) -> Client:
        headers = {"Crew-Control": self.control_token} if control and self.control_token else {}
        return Client(
            StreamableHttpTransport(self.mcp_url, headers=headers),
            mode="2026-07-28",
            timeout=self.timeout,
        )

    async def reply(
        self, prompt: str, *, user_id: str | None, chat_id: str | None, admin: bool
    ) -> AsyncIterator[str]:
        try:
            conversation = self.conversation(user_id, chat_id)
            if _RUN.fullmatch(prompt):
                async for chunk in self.run(conversation):
                    yield chunk
                return
            if command := self.control_command(prompt, conversation):
                if not admin or not self.control_token:
                    yield "This command requires an Open WebUI admin and a configured Crew control token."
                    return
                name, arguments = command
                async with self.client(control=True) as client:
                    reply = await client.call_tool(name, arguments)
                yield _json_block(reply.structured_content)
                return

            if not prompt:
                yield "Describe a goal to plan, such as **Formulate a crew to add 19 and 23**."
                return

            if not user_id or not chat_id:
                raise ValueError(
                    "Crew needs an Open WebUI chat ID to keep the proposal for review."
                )
            async with conversation.lock:
                yield "Preparing a Crew proposal.\n\n"
                result = await self.formulate(conversation, prompt)
                yield _proposal_text(result)
        except (ToolError, ValueError) as exc:
            yield f"Crew could not complete this request. {exc}"
        except Exception:  # noqa: BLE001 - Isolate unexpected upstream errors at the UI boundary.
            _LOG.exception("Crew chat request failed")
            yield "Crew could not reach its MCP service. Check the Crew server and retry."

    def control_command(self, prompt: str, conversation: Conversation) -> tuple[str, dict] | None:
        normalized = prompt.lower().rstrip(".!")
        if normalized in {"show running trees", "list running trees"}:
            return "list_running_trees", {}
        if normalized == "stop all trees":
            return "stop_trees", {}
        if match := _STOP.fullmatch(prompt):
            return "stop_trees", {"run_ids": re.split(r"[,\s]+", match[1].strip())}
        if match := _READ.fullmatch(prompt):
            return "get_saved_tree", {"name": match[1]}
        if normalized.startswith("save tree\n"):
            return "save_tree", _object(prompt.partition("\n")[2])
        if match := _SAVE.fullmatch(prompt):
            proposal = conversation.proposal
            if proposal is None or proposal.status != "ready" or len(proposal.trees) != 1:
                raise ValueError("Prepare a reviewed single-tree proposal before saving it.")
            item = proposal.trees[0]
            return "save_tree", {
                "name": match[1],
                "description": match[2] or item["objective"],
                "tree": item["tree"],
            }
        return None

    async def formulate(self, conversation: Conversation, prompt: str) -> FormulationResult:
        previous = conversation.proposal
        conversation.proposal = None
        conversation.approved = False
        request, *supplied = _INPUTS.split(prompt, maxsplit=1)
        plan = _FORMULATE.sub("", request).strip()
        inputs = _object(supplied[0]) if supplied else {}
        if revision := _REVISE.match(plan):
            if previous is None:
                raise ValueError("Prepare a proposal before requesting a revision.")
            plan = f"{conversation.request}\nOperator revision: {plan[revision.end() :]}"
            inputs = {**previous.inputs, **inputs}
        elif previous is not None and previous.status == "needs_input" and plan == request:
            plan = f"{conversation.request}\nOperator clarification: {plan}"
            inputs = {**previous.inputs, **inputs}
        async with self.client() as client:
            reply = await client.call_tool("formulate", {"plan": plan, "inputs": inputs})
        result = FormulationResult.model_validate(reply.structured_content)
        conversation.request = plan
        conversation.proposal = result
        return result

    async def run(self, conversation: Conversation) -> AsyncIterator[str]:
        async with conversation.lock:
            proposal = conversation.proposal
            if proposal is None or proposal.status != "ready":
                raise ValueError("Formulate a crew and review its proposal before running it.")
            if conversation.approved:
                raise ValueError("This proposal has already been submitted. Formulate a new run.")
            conversation.approved = True

        async with self.client() as client:
            # Retain all accepted tasks even if another tree is rejected at submission.
            tasks = await asyncio.gather(
                *(
                    call_tool_task(
                        client, "execute", {"tree": item["tree"], "inputs": proposal.inputs}
                    )
                    for item in proposal.trees
                ),
                return_exceptions=True,
            )
            queued = [task for task in tasks if not isinstance(task, BaseException)]
            if queued:
                ids = ", ".join(f"`{task.task_id}`" for task in queued)
                yield f"Started Crew tasks {ids}.\n\n"
            finished = iter(
                await asyncio.gather(*(task.result() for task in queued), return_exceptions=True)
            )
            for item, task in zip(proposal.trees, tasks, strict=True):
                yield f"**{item['objective']}**\n\n"
                if isinstance(task, BaseException):
                    yield f"Submission failed. {task}\n\n"
                    continue
                result = next(finished)
                if isinstance(result, BaseException):
                    yield f"Task `{task.task_id}` ended with an error. {result}\n\n"
                    continue
                yield _json_block(result.structured_content) + "\n\n"


def _sse(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def create_chat_app(
    mcp_url: str, *, timeout: float = 300, control_token: str | None = None
) -> Starlette:
    """Connect Open WebUI's chat completions to Crew's task-capable MCP client."""
    chat = CrewChat(mcp_url, timeout=timeout, control_token=control_token)
    model = {"id": MODEL, "name": "Crew", "object": "model", "owned_by": "crew", "created": 0}
    # Match the model connection credential generated by docker/openwebui.py.
    bearer = (
        "Bearer " + hmac.digest(control_token.encode(), b"crew-openwebui", "sha256").hex()
        if control_token
        else None
    )

    def authorized(request: Request) -> bool:
        return bearer is None or hmac.compare_digest(
            request.headers.get("Authorization", "").encode(), bearer.encode()
        )

    def unauthorized() -> JSONResponse:
        return JSONResponse(
            {"error": {"message": "Invalid Crew chat credentials."}}, status_code=401
        )

    async def models(request: Request) -> JSONResponse:
        if not authorized(request):
            return unauthorized()
        return JSONResponse({"object": "list", "data": [model]})

    async def completions(request: Request) -> JSONResponse | StreamingResponse:
        if not authorized(request):
            return unauthorized()
        try:
            completion = ChatCompletion.model_validate(await request.json())
            if completion.model != MODEL:
                raise ValueError("Select the Crew model to use the Crew MCP workflow.")
        except ValueError as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=400)

        prompt = next(
            (item.text().strip() for item in reversed(completion.messages) if item.role == "user"),
            "",
        )
        chunks = chat.reply(
            prompt,
            user_id=request.headers.get("X-OpenWebUI-User-Id"),
            chat_id=request.headers.get("X-OpenWebUI-Chat-Id"),
            admin=request.headers.get("X-OpenWebUI-User-Role") == "admin",
        )
        response = {
            "id": f"chatcmpl-{uuid4().hex}",
            "created": int(time.time()),
            "model": MODEL,
        }
        if not completion.stream:
            content = "".join([chunk async for chunk in chunks])
            return JSONResponse(
                {
                    **response,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )

        async def stream() -> AsyncIterator[str]:
            head = {**response, "object": "chat.completion.chunk"}
            yield _sse({**head, "choices": [{"index": 0, "delta": {"role": "assistant"}}]})
            async for chunk in chunks:
                yield _sse({**head, "choices": [{"index": 0, "delta": {"content": chunk}}]})
            yield _sse({**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return Starlette(
        routes=[
            Route("/v1/models", models),
            Route("/v1/chat/completions", completions, methods=["POST"]),
        ]
    )


def main() -> None:
    from crew.config import load_config

    config = load_config()
    webui = config.openwebui
    control_token = config.server.control_token
    app = create_chat_app(
        webui.mcp_url,
        timeout=webui.timeout,
        control_token=control_token.get_secret_value() if control_token else None,
    )
    uvicorn.run(app, host=webui.chat_host, port=webui.chat_port)


if __name__ == "__main__":
    main()
