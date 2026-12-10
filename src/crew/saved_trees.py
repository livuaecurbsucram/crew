"""Save operator-authored behavior trees as reusable action leaves."""

from collections.abc import Awaitable, Callable, Iterator, Sequence
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from crew.executor import Executor, NodeResult
from crew.registry import ActionRegistry, external_schema_validator
from crew.storage import Storage
from crew.tree import Action, Composite, Decorator, Leaf, Node, validate_tree

type SavedTreeName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z][a-zA-Z0-9_.-]{0,127}$")]
type SavedTreeDescription = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
]
type Schema = dict[str, JsonValue]


class SavedTree(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    name: SavedTreeName
    description: SavedTreeDescription
    tree: dict[str, JsonValue]
    input_schema: Schema
    output_schema: Schema


def _leaves(node: Node) -> Iterator[Leaf]:
    if isinstance(node, Composite):
        for child in node.children:
            yield from _leaves(child)
    elif isinstance(node, Decorator):
        yield from _leaves(node.child)
    else:
        yield node


def _referenced_inputs(value: JsonValue) -> Iterator[str]:
    if isinstance(value, dict):
        if len(value) == 1 and isinstance(name := value.get("$input"), str):
            yield name
        else:
            for item in value.values():
                yield from _referenced_inputs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _referenced_inputs(item)


def _object_schema(names: set[str]) -> Schema:
    return {
        "type": "object",
        "properties": {name: {} for name in sorted(names)},
        "additionalProperties": False,
    }


async def save_tree(
    storage: Storage,
    registry: ActionRegistry,
    *,
    name: str,
    description: str,
    tree: dict[str, JsonValue],
    input_schema: Schema | None = None,
    output_schema: Schema | None = None,
) -> SavedTree:
    if any(entry["name"] == name for entry in registry.catalog()):
        raise ValueError(f"Action {name!r} is already registered. Use a new name for a revision.")

    # Validating against existing leaves makes reusable definitions an acyclic graph.
    node = validate_tree(tree, registry)
    leaves = list(_leaves(node))
    inputs = {
        key for leaf in leaves for value in leaf.args.values() for key in _referenced_inputs(value)
    }
    outputs = {leaf.save_as for leaf in leaves if isinstance(leaf, Action) and leaf.save_as}
    schema = _object_schema(inputs) if input_schema is None else input_schema
    output = _object_schema(outputs) if output_schema is None else output_schema
    external_schema_validator(schema, require_object=True)
    external_schema_validator(output, require_object=True)
    if inputs:
        schema = {**schema, "required": sorted(inputs.union(schema.get("required", [])))}
    missing_outputs = set(output.get("required", [])).difference(outputs)
    if missing_outputs:
        raise ValueError(
            f"Required outputs are missing save_as names: {', '.join(sorted(missing_outputs))}"
        )
    definition = SavedTree(
        name=name,
        description=description,
        tree=node.model_dump(mode="json", exclude_defaults=True),
        input_schema=schema,
        output_schema=output,
    )
    await storage.save_tree(definition.model_dump(mode="json"))
    return definition


def _failure_detail(result: NodeResult) -> str | None:
    if result.error:
        return result.error
    for child in reversed(result.children):
        if not child.succeeded and (detail := _failure_detail(child)):
            return detail
    return None


def bind_saved_trees(registry: ActionRegistry, rows: Sequence[dict[str, Any]]) -> None:
    """Bind saved definitions to a complete registry snapshot used for nested calls."""
    executor = Executor(registry)

    def handler(definition: SavedTree) -> Callable[[dict[str, JsonValue]], Awaitable[JsonValue]]:
        async def run(inputs: dict[str, JsonValue]) -> JsonValue:
            node = validate_tree(definition.tree, registry, inputs=inputs)
            result, outputs = await executor.execute_validated(node, inputs)
            if not result.succeeded:
                message = f"Saved tree {definition.name!r} failed"
                if detail := _failure_detail(result):
                    message = f"{message}: {detail}"
                raise RuntimeError(message)
            return outputs

        return run

    for row in rows:
        definition = SavedTree.model_validate(row)
        registry.register_external(
            definition.name,
            definition.description,
            definition.input_schema,
            handler(definition),
            output_schema=definition.output_schema,
        )


def register_saved_tree_tools(
    server: FastMCP, storage: Storage, registry: Callable[[], Awaitable[ActionRegistry]]
) -> None:
    @server.tool(name="save_tree", tags={"crew-control"})
    async def save(
        name: SavedTreeName,
        description: SavedTreeDescription,
        tree: Annotated[dict[str, JsonValue], Field(description="The reviewed root tree to save")],
        input_schema: Annotated[
            Schema | None,
            Field(description="JSON Schema for the inputs. Crew requires every referenced input."),
        ] = None,
        output_schema: Annotated[
            Schema | None, Field(description="JSON Schema for the map of named outputs")
        ] = None,
    ) -> SavedTree:
        """Save a reviewed tree under a new name so other trees can use it as an action."""
        try:
            return await save_tree(
                storage,
                await registry(),
                name=name,
                description=description,
                tree=tree,
                input_schema=input_schema,
                output_schema=output_schema,
            )
        except APIError as exc:
            raise ToolError("Docker Model Runner could not embed the tree description") from exc
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(tags={"crew-control"})
    async def get_saved_tree(name: SavedTreeName) -> SavedTree:
        """Show the reusable tree definition and its schemas for operator review."""
        row = await storage.saved_tree(name)
        if row is None:
            raise ToolError(f"No saved tree named {name!r}")
        return SavedTree.model_validate(row)
