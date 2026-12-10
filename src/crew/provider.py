"""Client for registering and serving external Crew actions over WebSocket."""

import asyncio
import json
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Self, TypedDict
from urllib.parse import urlsplit

from pydantic import JsonValue
from websockets.asyncio.client import ClientConnection, connect

PROVIDER_PATH = "/api/v1/providers/ws"


class ProviderProtocolError(RuntimeError):
    """The server rejected a provider message or sent an unexpected frame."""


@dataclass(frozen=True)
class Invocation:
    id: str
    action: str
    input: dict[str, JsonValue]


class ProviderRegistration(TypedDict):
    provider_id: str
    token: str
    actions: list[str]


def provider_websocket_url(server_url: str) -> str:
    """Resolve a Crew server URL to its provider WebSocket endpoint."""
    address = urlsplit(server_url)
    scheme = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}.get(address.scheme)
    if scheme is None or not address.hostname:
        raise ValueError("A Crew server URL with an HTTP or WebSocket scheme is required")
    path = address.path.rstrip("/")
    if not path.endswith(PROVIDER_PATH):
        path = f"{path.removesuffix('/mcp')}{PROVIDER_PATH}"
    return address._replace(scheme=scheme, path=path, fragment="").geturl()


class ProviderClient:
    """Hold one socket for registration, invocation delivery, and results."""

    def __init__(
        self,
        server_url: str,
        actions: list[dict],
        *,
        provider_token: str | None = None,
        registration_token: str | None = None,
        registration_timeout: float = 240,
    ) -> None:
        self.url = provider_websocket_url(server_url)
        self.actions = actions
        self.provider_token = provider_token or secrets.token_urlsafe(32)
        self.registration_token = registration_token
        self.registration_timeout = registration_timeout
        self.registration: ProviderRegistration | None = None
        self._socket: ClientConnection | None = None

    async def __aenter__(self) -> Self:
        if self._socket is not None:
            raise RuntimeError("The provider is already connected")
        headers = (
            {"Authorization": f"Bearer {self.registration_token}"}
            if self.registration_token
            else None
        )
        socket = await connect(self.url, additional_headers=headers)
        try:
            await socket.send(
                json.dumps(
                    {
                        "type": "register",
                        "actions": self.actions,
                        "provider_token": self.provider_token,
                    },
                    allow_nan=False,
                )
            )
            reply = await asyncio.wait_for(socket.recv(), self.registration_timeout)
            message = self._parse_message(reply)
            if message["type"] != "registered":
                raise ProviderProtocolError(message.get("message", "Provider registration failed"))
            self.registration = ProviderRegistration(
                provider_id=message["provider_id"],
                token=message["token"],
                actions=message["actions"],
            )
        except BaseException:
            await socket.close()
            raise
        self._socket = socket
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._socket is not None:
            await self._socket.close()
            self._socket = None

    async def serve(self, handler: Callable[[Invocation], Awaitable[JsonValue]]) -> None:
        """Run incoming actions concurrently and post each result on the same socket."""
        socket = self._socket
        if socket is None:
            raise RuntimeError("Enter the provider context before serving actions")
        running: dict[str, asyncio.Task[None]] = {}

        async def run(invocation: Invocation) -> None:
            message = {"type": "result", "id": invocation.id}
            try:
                try:
                    output = await handler(invocation)
                    payload = json.dumps({**message, "output": output}, allow_nan=False)
                except Exception as exc:  # noqa: BLE001 - Handler failures are action results.
                    payload = json.dumps(
                        {**message, "error": (str(exc) or type(exc).__name__)[:4096]}
                    )
                await socket.send(payload)
            finally:
                running.pop(invocation.id, None)

        async with asyncio.TaskGroup() as workers:
            try:
                async for frame in socket:
                    message = self._parse_message(frame)
                    match message["type"]:
                        case "invoke":
                            job = Invocation(message["id"], message["action"], message["input"])
                            if job.id in running:
                                raise ProviderProtocolError(
                                    "Invocation was delivered more than once"
                                )
                            running[job.id] = workers.create_task(run(job))
                        case "cancel":
                            if task := running.get(message["id"]):
                                task.cancel()
                        case "result_ack":
                            continue
                        case "error" if message.get("code") == 409 and message.get("id"):
                            # A completion can cross a timeout or cancellation on the wire.
                            continue
                        case "error":
                            raise ProviderProtocolError(
                                message.get("message", "Provider request failed")
                            )
                        case _:
                            raise ProviderProtocolError("Unexpected provider message")
            finally:
                for task in running.values():
                    task.cancel()

    @staticmethod
    def _parse_message(frame: str | bytes) -> dict:
        try:
            message = json.loads(frame)
        except ValueError as exc:
            raise ProviderProtocolError("Provider message must contain JSON") from exc
        if not isinstance(message, dict) or not isinstance(message.get("type"), str):
            raise ProviderProtocolError("Provider message requires a type")
        return message
