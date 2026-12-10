"""Serve action discovery, chat formulation, and execution over MCP."""

import os
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Annotated, Any
from uuid import uuid4

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.server.middleware.authorization import AuthMiddleware
from fastmcp.utilities.tasks import TaskConfig
from fastmcp_tasks import TasksExtension
from fastmcp_tasks.context import get_task_context
from mcp_types import CallToolRequestParams
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket

from crew.builtins import default_registry
from crew.channels import Channels, register_channel_actions
from crew.config import CrewConfig
from crew.control import CONTROL_TAG, RunningTree, RunningTrees, control_access
from crew.data import register_data_actions
from crew.embeddings import DMREmbedder, Embedder
from crew.execution_graph import ExecutionOutcome, build_execution_graph, execute_tree
from crew.external import make_provider_socket, register_external_routes
from crew.formulation import FormulationResult
from crew.formulation import formulate as formulate_plan
from crew.planning import make_dmr_model, make_dmr_reviewer
from crew.planning.contracts import ChatModel, TreeReviewer
from crew.planning.syntax import TREE_SYNTAX_GUIDE
from crew.provider import PROVIDER_PATH
from crew.registry import ActionRegistry
from crew.runtime import CrewRuntime
from crew.saved_trees import register_saved_tree_tools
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
    control_token: str | None = None,
    invocation_timeout: float | None = None,
    storage_url: str | None = None,
    settings: CrewConfig | None = None,
) -> FastMCP:
    """Create a server backed by an embedded catalog and graph checkpoint store."""
    config = settings if settings is not None else CrewConfig()
    if embedder is None:
        if settings is None:
            embedder = DMREmbedder.from_env()
        else:
            embeddings = config.embeddings
            embedder = DMREmbedder(
                embeddings.model,
                base_url=embeddings.base_url,
                dimension=embeddings.dimension,
                api_key=embeddings.api_key.get_secret_value(),
                timeout=embeddings.timeout,
            )
    storage = Storage(embedder, url=storage_url or config.storage.url)
    if registration_token is None and config.server.registration_token is not None:
        registration_token = config.server.registration_token.get_secret_value()
    if control_token is None and config.server.control_token is not None:
        control_token = config.server.control_token.get_secret_value()

    channels = Channels(storage)
    actions = registry.copy() if registry is not None else default_registry()
    register_channel_actions(actions, channels)
    register_data_actions(actions, storage)
    runtime = CrewRuntime(
        actions,
        storage,
        invocation_timeout=(
            config.server.invocation_timeout if invocation_timeout is None else invocation_timeout
        ),
    )
    runs = RunningTrees()
    checkpointer = storage.checkpointer()

    @asynccontextmanager
    async def lifespan(_server: FastMCP):
        async with storage:
            await checkpointer.setup()
            yield {}

    server = CrewServer(
        "crew",
        version=version("crew"),
        lifespan=lifespan,
        provider_socket=make_provider_socket(
            runtime, registration_token=registration_token, channels=channels
        ),
    )
    server.add_middleware(AuthMiddleware(control_access(control_token)))
    server.add_middleware(ExecutionValidation(runtime))
    server.add_extension(TasksExtension(url="memory://"))
    register_external_routes(server, runtime, registration_token=registration_token)
    register_saved_tree_tools(server, storage, runtime.registry)

    @server.tool(tags={CONTROL_TAG})
    async def list_running_trees() -> list[RunningTree]:
        """List running behavior trees with their execution IDs and start times."""
        return runs.list()

    @server.tool(tags={CONTROL_TAG})
    async def stop_trees(
        run_ids: Annotated[
            list[str] | None, Field(description="Execution IDs to stop. Omit to stop every tree.")
        ] = None,
    ) -> list[str]:
        """Request cancellation of selected running trees or all running trees."""
        return runs.stop(run_ids)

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
        planner = config.planner
        model_settings = dict(
            model=planner.model,
            base_url=planner.base_url,
            timeout=planner.timeout,
            api_key=planner.api_key.get_secret_value(),
        )
        if settings is None:
            model_settings["model"] = os.getenv("CREW_DMR_MODEL", planner.model)
            model_settings["base_url"] = os.getenv("CREW_DMR_URL", planner.base_url)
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
                concurrency=planner.concurrency,
                search_limit=planner.search_limit,
                max_attempts=planner.max_attempts,
                checkpointer=checkpointer,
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
            task = get_task_context()
            run_id = task.task_id if task is not None else uuid4().hex
            with runs.track(run_id, tree):
                graph = build_execution_graph(await runtime.registry(), checkpointer=checkpointer)
                return await execute_tree(
                    graph, tree, inputs, config={"configurable": {"thread_id": f"execute:{run_id}"}}
                )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    return server
