"""Provider registration and invocation exchange over HTTP and WebSockets."""

import asyncio
import hashlib
import hmac
import json
import secrets
from collections.abc import Awaitable, Callable
from ipaddress import ip_address
from typing import Annotated, Literal, TypedDict
from urllib.parse import urlsplit
from uuid import uuid4

from fastmcp import FastMCP
from jsonschema.exceptions import ValidationError as JSONSchemaError
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, TypeAdapter
from referencing.exceptions import Unresolvable
from starlette.requests import HTTPConnection, Request
from starlette.responses import JSONResponse, Response
from starlette.websockets import WebSocket, WebSocketDisconnect

from crew.channels import DEFAULT_RECEIVE_SECONDS, ChannelName, Channels, ReceiveSeconds
from crew.registry import external_schema_validator
from crew.runtime import CrewRuntime, ProviderConnection, ProviderDeliveryConflict

ActionName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z][a-zA-Z0-9_.-]{0,127}$")]
Description = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
]


class ProviderModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


class ActionSpec(ProviderModel):
    name: ActionName
    description: Description
    input_schema: dict[str, JsonValue]
    output_schema: dict[str, JsonValue] | None = None


class Registration(ProviderModel):
    actions: Annotated[list[ActionSpec], Field(min_length=1, max_length=256)]
    provider_token: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{32,128}$")] | None = (
        None
    )


class SocketRegistration(Registration):
    type: Literal["register"]


class RegisteredProvider(TypedDict):
    provider_id: str
    token: str
    actions: list[str]


class ProducedOutput(ProviderModel):
    output: JsonValue


class ActionFailure(ProviderModel):
    error: Description


class SocketResult(ProviderModel):
    type: Literal["result"]
    id: Annotated[str, StringConstraints(min_length=1, max_length=128)]


class SocketOutput(SocketResult, ProducedOutput):
    pass


class SocketFailure(SocketResult, ActionFailure):
    pass


type ChannelRequestId = Annotated[str, StringConstraints(min_length=1, max_length=128)]


class SocketChannelRequest(ProviderModel):
    request_id: ChannelRequestId
    channel: ChannelName


class SocketChannelSend(SocketChannelRequest):
    type: Literal["channel_send"]
    value: JsonValue


class SocketChannelReceive(SocketChannelRequest):
    type: Literal["channel_receive"]
    timeout_seconds: ReceiveSeconds = DEFAULT_RECEIVE_SECONDS


class SocketChannelCancel(ProviderModel):
    type: Literal["channel_cancel"]
    request_id: ChannelRequestId


_completion = TypeAdapter(ProducedOutput | ActionFailure)
_socket_message = TypeAdapter(
    SocketOutput | SocketFailure | SocketChannelSend | SocketChannelReceive | SocketChannelCancel
)


class ProviderRequestError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _error(status: int, message: str) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse({"error": message}, status_code=status, headers=headers)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _bearer(request: HTTPConnection) -> str:
    scheme, _, value = request.headers.get("Authorization", "").partition(" ")
    return value if scheme.lower() == "bearer" else ""


def _check_registration_token(request: HTTPConnection, registration_token: str | None) -> None:
    if registration_token and not hmac.compare_digest(
        _token_hash(registration_token), _token_hash(_bearer(request))
    ):
        raise ProviderRequestError(401, "A registration token is required")


async def _register(runtime: CrewRuntime, body: Registration) -> tuple[RegisteredProvider, int]:
    for action in body.actions:
        try:
            external_schema_validator(action.input_schema, require_object=True)
            if action.output_schema is not None:
                external_schema_validator(action.output_schema)
        except ValueError as exc:
            raise ProviderRequestError(422, str(exc)) from exc

    names = [action.name for action in body.actions]
    builtin_names = {entry["name"] for entry in runtime.builtins.catalog()}
    if len(set(names)) != len(names) or builtin_names.intersection(names):
        raise ProviderRequestError(
            409, "Action names must be unique across all providers and built-ins"
        )

    token = body.provider_token or secrets.token_urlsafe(32)
    digest = _token_hash(token)
    provider = digest[:32] if body.provider_token else uuid4().hex
    definitions = {action.name: action.model_dump(exclude_none=True) for action in body.actions}
    reply = RegisteredProvider(provider_id=provider, token=token, actions=names)

    async def resume_existing() -> tuple[RegisteredProvider, int]:
        rows = await runtime.storage.actions()
        stored = {
            row["name"]: {
                key: value
                for key, value in row.items()
                if key != "provider_id" and value is not None
            }
            for row in rows
            if row["provider_id"] == provider
        }
        if stored != definitions:
            raise ProviderRequestError(
                409, "Provider token is already registered with a different catalog"
            )
        return reply, 200

    if body.provider_token and await runtime.storage.token_hash(provider) == digest:
        return await resume_existing()
    try:
        await runtime.storage.register(provider, digest, list(definitions.values()))
    except ValueError as exc:
        if body.provider_token and await runtime.storage.token_hash(provider) == digest:
            return await resume_existing()
        raise ProviderRequestError(409, str(exc)) from exc
    except APIError as exc:
        raise ProviderRequestError(
            503, "Docker Model Runner could not embed the action descriptions"
        ) from exc
    return reply, 201


async def _submit_result(
    runtime: CrewRuntime,
    provider: str,
    invocation_id: str,
    result: dict,
    *,
    connection: ProviderConnection | None = None,
) -> None:
    invocation = await runtime.storage.invocation(provider, invocation_id)
    if invocation is None:
        raise ProviderRequestError(404, "Invocation not found")
    if invocation["status"] != "running":
        raise ProviderRequestError(409, "Only a claimed, running invocation accepts a result")
    if "output" in result:
        action = await runtime.storage.action(invocation["action"])
        schema = action.get("output_schema") if action else None
        if schema is not None:
            try:
                external_schema_validator(schema).validate(result["output"])
            except JSONSchemaError as exc:
                raise ProviderRequestError(422, exc.message) from exc
            except Unresolvable as exc:
                raise ProviderRequestError(
                    422, f"Unresolvable output schema reference: {exc}"
                ) from exc

    try:
        published = await runtime.publish(provider, invocation_id, result, connection=connection)
    except ProviderDeliveryConflict as exc:
        raise ProviderRequestError(409, str(exc)) from exc
    if not published:
        raise ProviderRequestError(409, "The invocation is already finished")


def register_external_routes(
    server: FastMCP, runtime: CrewRuntime, *, registration_token: str | None = None
) -> None:
    """Expose the polling provider API beside the Streamable HTTP endpoint."""

    async def authorized(request: Request, provider: str) -> bool:
        expected = await runtime.storage.token_hash(provider)
        token = _bearer(request)
        return bool(expected and token and hmac.compare_digest(expected, _token_hash(token)))

    @server.custom_route("/api/v1/providers", methods=["POST"])
    async def register(request: Request) -> Response:
        try:
            _check_registration_token(request, registration_token)
            body = Registration.model_validate_json(await request.body())
            reply, status = await _register(runtime, body)
        except ProviderRequestError as exc:
            return _error(exc.status, str(exc))
        except ValueError as exc:
            return _error(422, str(exc))
        return JSONResponse(reply, status_code=status)

    @server.custom_route("/api/v1/providers/{provider}/claim", methods=["POST"])
    async def claim(request: Request) -> Response:
        provider = request.path_params["provider"]
        if not await authorized(request, provider):
            return _error(401, "Invalid provider credentials")
        try:
            invocation = await runtime.claim_http(provider)
        except ProviderDeliveryConflict as exc:
            return _error(409, str(exc))
        return JSONResponse({"invocation": invocation})

    @server.custom_route(
        "/api/v1/providers/{provider}/invocations/{invocation_id}", methods=["GET"]
    )
    async def invocation_status(request: Request) -> Response:
        provider = request.path_params["provider"]
        if not await authorized(request, provider):
            return _error(401, "Invalid provider credentials")
        invocation = await runtime.storage.invocation(
            provider, request.path_params["invocation_id"]
        )
        if invocation is None:
            return _error(404, "Invocation not found")
        return JSONResponse({"status": invocation["status"]})

    @server.custom_route(
        "/api/v1/providers/{provider}/invocations/{invocation_id}/result", methods=["POST"]
    )
    async def submit_result(request: Request) -> Response:
        provider = request.path_params["provider"]
        invocation_id = request.path_params["invocation_id"]
        if not await authorized(request, provider):
            return _error(401, "Invalid provider credentials")
        try:
            result = _completion.validate_json(await request.body()).model_dump()
            await _submit_result(runtime, provider, invocation_id, result)
        except ProviderRequestError as exc:
            return _error(exc.status, str(exc))
        except ValueError as exc:
            return _error(422, str(exc))
        return Response(status_code=204)


def _check_browser_origin(socket: WebSocket, registration_token: str | None) -> None:
    origin = socket.headers.get("Origin")
    if origin is None:
        return
    try:
        parsed = urlsplit(origin)
    except ValueError as exc:
        raise ProviderRequestError(403, "Invalid WebSocket origin") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.netloc.lower() != socket.headers.get("Host", "").lower()
    ):
        raise ProviderRequestError(403, "WebSocket origin must match the request host")
    if registration_token or parsed.hostname in {"localhost", "localhost."}:
        return
    try:
        loopback = ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise ProviderRequestError(
            403, "Remote browser origins require a configured registration token"
        )


async def _receive_text(socket: WebSocket) -> str:
    message = await socket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message["code"], message.get("reason"))
    text = message.get("text")
    if text is None:
        raise ValueError("Provider messages must use JSON text frames")
    return text


def _channel_request_id(raw: str) -> str | None:
    try:
        message = json.loads(raw)
    except ValueError, RecursionError:
        return None
    if not isinstance(message, dict) or message.get("type") not in (
        "channel_send",
        "channel_receive",
        "channel_cancel",
    ):
        return None
    request_id = message.get("request_id")
    return request_id if isinstance(request_id, str) and 1 <= len(request_id) <= 128 else None


async def _provider_exchange(
    socket: WebSocket,
    runtime: CrewRuntime,
    provider: str,
    connection: ProviderConnection,
    channels: Channels | None,
) -> None:
    send_lock = asyncio.Lock()
    channel_tasks: dict[str, asyncio.Task[None]] = {}

    async def send(message: dict) -> None:
        async with send_lock:
            await socket.send_json(message)

    async def dispatch() -> None:
        while not connection.closed:
            await connection.available.wait()
            connection.available.clear()
            while not connection.closed:
                message = await runtime.next_provider_message(provider, connection)
                if message is None or connection.closed:
                    break
                await send(message)

    async def channel_error(request_id: str, code: int, message: str) -> None:
        await send({"type": "error", "request_id": request_id, "code": code, "message": message})

    async def run_channel(request: SocketChannelSend | SocketChannelReceive) -> None:
        if channels is None:
            await channel_error(request.request_id, 404, "Provider channels are unavailable")
            return
        try:
            if isinstance(request, SocketChannelSend):
                message = await channels.send(request.channel, request.value)
            else:
                message = await channels.receive(
                    request.channel, timeout_seconds=request.timeout_seconds
                )
        except ValueError as exc:
            await channel_error(request.request_id, 422, str(exc))
        else:
            await send(
                {"type": "channel_result", "request_id": request.request_id, "message": message}
            )

    async def receive_messages(tasks: asyncio.TaskGroup) -> None:
        while True:
            raw = None
            try:
                raw = await _receive_text(socket)
                response = _socket_message.validate_json(raw)
            except ValueError as exc:
                request_id = _channel_request_id(raw) if raw is not None else None
                if request_id is None:
                    await send({"type": "error", "code": 422, "message": str(exc)})
                else:
                    await channel_error(request_id, 422, str(exc))
                continue

            if isinstance(response, SocketChannelCancel):
                if task := channel_tasks.get(response.request_id):
                    task.cancel()
                continue
            if isinstance(response, SocketChannelSend | SocketChannelReceive):
                request_id = response.request_id
                if request_id in channel_tasks:
                    await channel_error(request_id, 409, "Channel request is already pending")
                else:
                    task = tasks.create_task(run_channel(response))
                    channel_tasks[request_id] = task
                    task.add_done_callback(
                        lambda _, request_id=request_id: channel_tasks.pop(request_id, None)
                    )
                continue

            invocation_id = response.id
            try:
                await _submit_result(
                    runtime,
                    provider,
                    invocation_id,
                    response.model_dump(exclude={"type", "id"}),
                    connection=connection,
                )
            except ProviderRequestError as exc:
                await send(
                    {"type": "error", "id": invocation_id, "code": exc.status, "message": str(exc)}
                )
            else:
                await send({"type": "result_ack", "id": invocation_id})

    try:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(dispatch())
            try:
                await receive_messages(tasks)
            except WebSocketDisconnect:
                pass
            finally:
                # Let any claim already in the database finish so it can be settled on disconnect.
                connection.stop()
                for task in channel_tasks.values():
                    task.cancel()
    except* WebSocketDisconnect:
        pass


def make_provider_socket(
    runtime: CrewRuntime,
    *,
    registration_token: str | None = None,
    channels: Channels | None = None,
) -> Callable[[WebSocket], Awaitable[None]]:
    """Build the provider route for registration, pushed invocations, and channels."""

    async def provider_socket(socket: WebSocket) -> None:
        await socket.accept()
        try:
            try:
                _check_browser_origin(socket, registration_token)
                _check_registration_token(socket, registration_token)
                try:
                    body = SocketRegistration.model_validate_json(await _receive_text(socket))
                except ValueError as exc:
                    raise ProviderRequestError(422, str(exc)) from exc
                reply, _ = await _register(runtime, body)
                provider = reply["provider_id"]
                try:
                    async with runtime.connect_provider(provider) as connection:
                        await socket.send_json({"type": "registered", **reply})
                        await _provider_exchange(socket, runtime, provider, connection, channels)
                except ProviderDeliveryConflict as exc:
                    raise ProviderRequestError(409, str(exc)) from exc
            except ProviderRequestError as exc:
                await socket.send_json({"type": "error", "code": exc.status, "message": str(exc)})
                await socket.close(code=1008)
        except WebSocketDisconnect:
            pass

    return provider_socket
