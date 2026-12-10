"""Serve action discovery, chat formulation, and execution over MCP."""

import os
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.utilities.tasks import TaskConfig
from fastmcp_tasks import TasksExtension
from mcp_types import CallToolRequestParams
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket

from crew.builtins import default_registry
from crew.channels import Channels, register_channel_actions
from crew.embeddings import DMREmbedder, Embedder
from crew.execution_graph import ExecutionOutcome, build_execution_graph, execute_tree
from crew.external import make_provider_socket, register_external_routes
from crew.formulation import FormulationResult
from crew.formulation import formulate as formulate_plan
from crew.planning import DMR_BASE_URL, DMR_MODEL, make_dmr_model, make_dmr_reviewer
from crew.planning.contracts import ChatModel, TreeReviewer
from crew.planning.syntax import TREE_SYNTAX_GUIDE
from crew.provider import PROVIDER_PATH
from crew.registry import ActionRegistry
from crew.runtime import CrewRuntime
from crew.storage import Storage
from crew.tree import validate_tree


class CrewServer(FastMCP):
    def __init__(self, *args, provider_socket: Callable[[WebSocket], Awaitable[None]], **kwargs):
        super().__init__(*args, **kwargs)
        self.provider_socket = provider_socket

    def http_app(self, *args, **kwargs):
        app = super().http_app(*args, **kwargs)
        app.router.routes.append(WebSocketRoute(PROVIDER_PATH, self.provider_socket))
        return app


class ExecutionRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    tree: dict[str, JsonValue]
    inputs: dict[str, JsonValue] | None = None


class ExecutionValidation(Middleware):
    def __init__(self, runtime: CrewRuntime) -> None:
        self.runtime = runtime

    async def on_call_tool(self, context: MiddlewareContext[CallToolRequestParams], call_next):
        # Validate against current registrations before the native task extension enqueues.
        if context.message.name == "execute":
            try:
                request = ExecutionRequest.model_validate(context.message.arguments or {})
                validate_tree(
                    request.tree, await self.runtime.registry(), inputs=request.inputs or {}
                )
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
        return await call_next(context)


def create_server(
    registry: ActionRegistry | None = None,
    *,
    embedder: Embedder | None = None,
    planning_model: ChatModel | None = None,
    reviewer: TreeReviewer | None = None,
    registration_token: str | None = None,
    invocation_timeout: float = 60,
) -> FastMCP:
    """Create a server with one in-memory action catalog and invocation store."""
    storage = Storage(embedder if embedder is not None else DMREmbedder.from_env())
    channels = Channels(storage)
    actions = registry.copy() if registry is not None else default_registry()
    register_channel_actions(actions, channels)
    runtime = CrewRuntime(actions, storage, invocation_timeout=invocation_timeout)

    @asynccontextmanager
    async def lifespan(_server: FastMCP):
        async with storage:
            yield {}

    server = CrewServer(
        "crew",
        version=version("crew"),
        lifespan=lifespan,
        provider_socket=make_provider_socket(
            runtime, registration_token=registration_token, channels=channels
        ),
    )
    server.add_middleware(ExecutionValidation(runtime))
    server.add_extension(TasksExtension(url="memory://"))
    register_external_routes(server, runtime, registration_token=registration_token)

    @server.resource("crew://behavior-tree-syntax", mime_type="text/plain")
    def behavior_tree_syntax() -> str:
        """Guide for translating requests into Crew control flow and JSON trees."""
        return TREE_SYNTAX_GUIDE

    @server.tool
    async def search(query: str, limit: Annotated[int, Field(ge=1)] = 10) -> list[dict[str, Any]]:
        """Discover relevant Crew actions and conditions and their argument schemas."""
        try:
            return await runtime.search(query, limit=limit)
        except APIError as exc:
            raise ToolError("Docker Model Runner could not embed the action search query") from exc
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool
    async def formulate(
        plan: Annotated[
            str, Field(description="The user's goal and constraints in natural language")
        ],
        inputs: Annotated[
            dict[str, JsonValue] | None,
            Field(description="Named input values supplied by the user"),
        ] = None,
    ) -> FormulationResult:
        """Prepare a Crew plan for discussion in chat.

        Use this when the user describes work in natural language. Return relevant
        actions, proposed behavior trees, and a plain-language summary or a
        clarification question. Show the proposal to the user for review.
        """
        model_settings = {
            "model": os.getenv("CREW_DMR_MODEL", DMR_MODEL),
            "base_url": os.getenv("CREW_DMR_URL", DMR_BASE_URL),
        }
        model = planning_model if planning_model is not None else make_dmr_model(**model_settings)
        batch_review = reviewer
        if batch_review is None and planning_model is None:
            batch_review = make_dmr_reviewer(**model_settings)
        try:
            return await formulate_plan(
                plan,
                await runtime.registry(),
                model=model,
                search=runtime.search,
                inputs=inputs,
                reviewer=batch_review,
            )
        except APIError:
            return FormulationResult(
                status="unavailable",
                summary="Docker Model Runner is temporarily unavailable. Retry the plan shortly.",
                inputs=inputs or {},
            )

    @server.tool(task=TaskConfig(mode="required"))
    async def execute(
        tree: Annotated[dict[str, JsonValue], Field(description="Root node of the behavior tree")],
        inputs: Annotated[
            dict[str, JsonValue] | None,
            Field(description="Values referenced by $input in the tree"),
        ] = None,
    ) -> ExecutionOutcome:
        """Validate and run a behavior tree as a trackable MCP task.

        Every node has a type. Sequence, selector, and parallel use children.
        Inverter, retry, and timeout use child. Leaves take a registered name
        and args. An action can name its output with save_as for later $output
        references. Use formulate to prepare trees from natural language.
        """
        try:
            graph = build_execution_graph(await runtime.registry())
            return await execute_tree(graph, tree, inputs)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    return server
