"""Expose the action catalog and behavior-tree executor over MCP."""

from importlib.metadata import version
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tasks import TaskConfig
from fastmcp_tasks import TasksExtension
from pydantic import AfterValidator, Field

from crew.builtins import default_registry
from crew.executor import Executor, NodeResult
from crew.registry import ActionRegistry
from crew.tree import validate_tree


def create_server(registry: ActionRegistry | None = None) -> FastMCP:
    """Create the MCP server with the supplied registry of executable leaves."""
    if registry is None:
        registry = default_registry()

    server = FastMCP("crew", version=version("crew"))
    server.add_extension(TasksExtension())
    executor = Executor(registry)

    def validate_submission(tree: dict[str, Any]) -> dict[str, Any]:
        # FastMCP validates the tool signature before creating a task.
        validate_tree(tree, registry)
        return tree

    @server.tool
    def search(query: str, limit: Annotated[int, Field(ge=1)] = 10) -> list[dict[str, Any]]:
        """Rank registered leaves by relevance and return their argument schemas."""
        try:
            return registry.search(query, limit=limit)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(task=TaskConfig(mode="required"))
    async def execute(
        tree: Annotated[
            dict[str, Any],
            Field(description="Root node of the behavior tree."),
            AfterValidator(validate_submission),
        ],
    ) -> NodeResult:
        """Validate and execute a behavior tree as a trackable MCP task.

        Supply a JSON object with a `type` on every node. Sequence, selector and
        parallel nodes take `children`. Inverter, retry and timeout nodes take a
        `child`. Retry also takes `attempts`, and timeout takes `seconds`.
        Action and condition nodes take a registered `name` and `args`.
        Use search to discover available leaves and their arguments.
        """
        try:
            return await executor.execute(tree)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    return server
