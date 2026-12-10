"""Client for registering and serving external Crew actions over WebSocket."""

import asyncio
import json
import secrets
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from types import TracebackType
from typing import Self, TypedDict
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import JsonValue
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from crew.channels import DEFAULT_RECEIVE_SECONDS, ChannelMessage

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
    """Hold one socket for registration, invocations, results, and channel messages."""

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
        self._reader: asyncio.Task[None] | None = None
        self._read_error: Exception | None = None
        self._events: asyncio.Queue[dict | None] = asyncio.Queue()
        self._requests: dict[str, asyncio.Future[ChannelMessage | None]] = {}
        self._serving = False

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
        self._events = asyncio.Queue()
        self._read_error = None
        self._reader = asyncio.create_task(self._read_messages(socket))
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._socket is not None:
            await self._socket.close()
            if self._reader is not None:
                await self._reader
            self._socket = None
            self._reader = None

    async def channel_send(self, channel: str, value: JsonValue) -> ChannelMessage:
        """Enqueue a channel value and return its message envelope."""
        message = await self._channel_request("channel_send", channel, value=value)
        if message is None:
            raise ProviderProtocolError("Channel send requires a message")
        return message

    async def channel_receive(
        self, channel: str, *, timeout_seconds: float = DEFAULT_RECEIVE_SECONDS
    ) -> ChannelMessage | None:
        """Consume the next message, returning None when the receive times out."""
        return await self._channel_request(
            "channel_receive", channel, timeout_seconds=timeout_seconds
        )

    async def _channel_request(
        self, kind: str, channel: str, **fields: JsonValue
    ) -> ChannelMessage | None:
        socket = self._socket
        if socket is None or self._reader is None:
            raise RuntimeError("Enter the provider context before using channels")
        if self._reader.done():
            raise ProviderProtocolError("Provider WebSocket closed") from self._read_error

        request_id = uuid4().hex
        payload = json.dumps(
            {"type": kind, "request_id": request_id, "channel": channel, **fields},
            allow_nan=False,
        )
        reply = asyncio.get_running_loop().create_future()
        self._requests[request_id] = reply
        try:
            await socket.send(payload)
            return await reply
        except ConnectionClosed as exc:
            raise ProviderProtocolError("Provider WebSocket closed") from exc
        except asyncio.CancelledError:
            if kind == "channel_receive":
                with suppress(ConnectionClosed):
                    await socket.send(
                        json.dumps({"type": "channel_cancel", "request_id": request_id})
                    )
            raise
        finally:
            del self._requests[request_id]
            if not reply.cancel() and not reply.cancelled():
                reply.exception()

    async def _read_messages(self, socket: ClientConnection) -> None:
        try:
            async for frame in socket:
                message = self._parse_message(frame)
                match message["type"]:
                    case "invoke" | "cancel":
                        self._events.put_nowait(message)
                    case "channel_result" | "error" if "request_id" in message:
                        self._receive_channel_reply(message)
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
        except (ConnectionClosed, ProviderProtocolError) as exc:
            self._read_error = exc
            await socket.close()
        finally:
            self._events.put_nowait(None)
            for reply in self._requests.values():
                if not reply.done():
                    reply.set_exception(
                        self._read_error or ProviderProtocolError("Provider WebSocket closed")
                    )

    def _receive_channel_reply(self, message: dict) -> None:
        request_id = message["request_id"]
        if not isinstance(request_id, str):
            raise ProviderProtocolError("Channel reply requires a request ID")
        reply = self._requests.get(request_id)
        if reply is None or reply.done():
            return
        if message["type"] == "error":
            reply.set_exception(
                ProviderProtocolError(message.get("message", "Channel request failed"))
            )
        elif "message" not in message:
            raise ProviderProtocolError("Channel reply requires a message field")
        else:
            reply.set_result(message["message"])

    async def serve(self, handler: Callable[[Invocation], Awaitable[JsonValue]]) -> None:
        """Run incoming actions concurrently and post each result on the same socket."""
        socket = self._socket
        if socket is None:
            raise RuntimeError("Enter the provider context before serving actions")
        if self._serving:
            raise RuntimeError("The provider is already serving actions")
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

        self._serving = True
        try:
            async with asyncio.TaskGroup() as workers:
                try:
                    while (message := await self._events.get()) is not None:
                        if message["type"] == "cancel":
                            if task := running.get(message["id"]):
                                task.cancel()
                            continue
                        job = Invocation(message["id"], message["action"], message["input"])
                        if job.id in running:
                            raise ProviderProtocolError("Invocation was delivered more than once")
                        running[job.id] = workers.create_task(run(job))
                    self._events.put_nowait(None)
                finally:
                    for task in running.values():
                        task.cancel()
        finally:
            self._serving = False
        if self._read_error is not None:
            raise self._read_error

    @staticmethod
    def _parse_message(frame: str | bytes) -> dict:
        try:
            message = json.loads(frame)
        except (ValueError, RecursionError) as exc:
            raise ProviderProtocolError("Provider message must contain JSON") from exc
        if not isinstance(message, dict) or not isinstance(message.get("type"), str):
            raise ProviderProtocolError("Provider message requires a type")
        return message
