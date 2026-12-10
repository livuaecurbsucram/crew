"""Provider registration and invocation exchange over HTTP."""

import hashlib
import hmac
import secrets
from typing import Annotated
from uuid import uuid4

from fastmcp import FastMCP
from jsonschema.exceptions import ValidationError as JSONSchemaError
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, TypeAdapter
from referencing.exceptions import Unresolvable
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from crew.registry import external_schema_validator
from crew.runtime import CrewRuntime

ActionName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z][a-zA-Z0-9_.-]{0,127}$")]
Description = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
]


class ProviderModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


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


class ProducedOutput(ProviderModel):
    output: JsonValue


class ActionFailure(ProviderModel):
    error: Description


_completion = TypeAdapter(ProducedOutput | ActionFailure)


def _error(status: int, message: str) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse({"error": message}, status_code=status, headers=headers)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _bearer(request: Request) -> str:
    scheme, _, value = request.headers.get("Authorization", "").partition(" ")
    return value if scheme.lower() == "bearer" else ""


def register_external_routes(
    server: FastMCP, runtime: CrewRuntime, *, registration_token: str | None = None
) -> None:
    """Expose the provider-facing API beside the Streamable HTTP endpoint."""

    async def authorized(request: Request, provider: str) -> bool:
        expected = await runtime.storage.token_hash(provider)
        token = _bearer(request)
        return bool(expected and token and hmac.compare_digest(expected, _token_hash(token)))

    @server.custom_route("/api/v1/providers", methods=["POST"])
    async def register(request: Request) -> Response:
        if registration_token and not hmac.compare_digest(
            _token_hash(registration_token), _token_hash(_bearer(request))
        ):
            return _error(401, "A registration token is required")

        try:
            body = Registration.model_validate_json(await request.body())
            for action in body.actions:
                external_schema_validator(action.input_schema, require_object=True)
                if action.output_schema is not None:
                    external_schema_validator(action.output_schema)
        except ValueError as exc:
            return _error(422, str(exc))

        names = [action.name for action in body.actions]
        builtin_names = {entry["name"] for entry in runtime.builtins.catalog()}
        if len(set(names)) != len(names) or builtin_names.intersection(names):
            return _error(409, "Action names must be unique across all providers and built-ins")

        token = body.provider_token or secrets.token_urlsafe(32)
        digest = _token_hash(token)
        provider = digest[:32] if body.provider_token else uuid4().hex
        definitions = {action.name: action.model_dump(exclude_none=True) for action in body.actions}

        async def resume_existing() -> Response:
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
                return _error(409, "Provider token is already registered with a different catalog")
            return JSONResponse({"provider_id": provider, "token": token, "actions": names})

        if body.provider_token and await runtime.storage.token_hash(provider) == digest:
            return await resume_existing()
        try:
            await runtime.storage.register(provider, digest, list(definitions.values()))
        except ValueError as exc:
            if body.provider_token and await runtime.storage.token_hash(provider) == digest:
                return await resume_existing()
            return _error(409, str(exc))
        except APIError:
            return _error(503, "Docker Model Runner could not embed the action descriptions")
        return JSONResponse(
            {"provider_id": provider, "token": token, "actions": names}, status_code=201
        )

    @server.custom_route("/api/v1/providers/{provider}/claim", methods=["POST"])
    async def claim(request: Request) -> Response:
        provider = request.path_params["provider"]
        if not await authorized(request, provider):
            return _error(401, "Invalid provider credentials")
        return JSONResponse({"invocation": await runtime.storage.claim(provider)})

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
        except ValueError as exc:
            return _error(422, str(exc))

        invocation = await runtime.storage.invocation(provider, invocation_id)
        if invocation is None:
            return _error(404, "Invocation not found")
        if invocation["status"] != "running":
            return _error(409, "Only a claimed, running invocation accepts a result")
        if "output" in result:
            action = await runtime.storage.action(invocation["action"])
            schema = action.get("output_schema") if action else None
            if schema is not None:
                try:
                    external_schema_validator(schema).validate(result["output"])
                except JSONSchemaError as exc:
                    return _error(422, exc.message)
                except Unresolvable as exc:
                    return _error(422, f"Unresolvable output schema reference: {exc}")
        if not await runtime.publish(provider, invocation_id, result):
            return _error(409, "The invocation is already finished")
        return Response(status_code=204)
