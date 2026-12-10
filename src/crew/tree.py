"""The behavior tree wire format and validation against registered leaves."""

from collections.abc import Collection
from copy import deepcopy
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from crew.registry import ActionRegistry


class TreeNode(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, revalidate_instances="always", allow_inf_nan=False
    )


class Composite(TreeNode):
    children: Annotated[list[Node], Field(min_length=1)]


class Sequence(Composite):
    type: Literal["sequence"]


class Selector(Composite):
    type: Literal["selector"]


class Parallel(Composite):
    type: Literal["parallel"]


class Decorator(TreeNode):
    child: Node


class Inverter(Decorator):
    type: Literal["inverter"]


class Retry(Decorator):
    type: Literal["retry"]
    attempts: Annotated[int, Field(ge=1)]


class Timeout(Decorator):
    type: Literal["timeout"]
    seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Leaf(TreeNode):
    name: Annotated[str, Field(min_length=1)]
    args: dict[str, JsonValue] = Field(default_factory=dict)


class Action(Leaf):
    type: Literal["action"]
    save_as: (
        Annotated[
            str,
            Field(
                min_length=1, pattern=r"\S", description="Save a successful output under this name."
            ),
        ]
        | None
    ) = None


class Condition(Leaf):
    type: Literal["condition"]


Node = Annotated[
    Sequence | Selector | Parallel | Inverter | Retry | Timeout | Action | Condition,
    Field(discriminator="type"),
]

_adapter: TypeAdapter[Node] = TypeAdapter(Node)
_inputs_adapter = TypeAdapter(
    dict[str, JsonValue], config=ConfigDict(strict=True, allow_inf_nan=False)
)


def tree_schema() -> dict:
    """Return the JSON Schema for one tree, with the root node at the top level."""
    return _adapter.json_schema()


def parse_tree(tree: object) -> Node:
    """Parse the wire format without resolving registered leaves."""
    return _adapter.validate_python(tree)


def validate_inputs(inputs: object) -> dict[str, JsonValue]:
    return _inputs_adapter.validate_python(inputs)


def resolve_args(
    leaf: Leaf,
    inputs: dict[str, JsonValue] | None,
    outputs: dict[str, JsonValue],
    *,
    known_outputs: set[str] | None = None,
) -> tuple[dict[str, JsonValue], set[str]]:
    """Expand references and report arguments deferred until run time."""

    def expand(value: JsonValue) -> tuple[JsonValue, bool]:
        if isinstance(value, dict):
            if len(value) == 1:
                ((key, name),) = value.items()
                if key in ("$input", "$output"):
                    if not isinstance(name, str) or not name.strip():
                        raise ValueError(f"{key} requires a nonempty name")
                    if key == "$input" and inputs is None:
                        return None, True
                    if key == "$output" and known_outputs is not None:
                        if name not in known_outputs:
                            raise ValueError(
                                f"Output {name!r} is not declared earlier on this path"
                            )
                        return None, True
                    source = inputs if key == "$input" else outputs
                    if source is None or name not in source:
                        what = "Input" if key == "$input" else "Output"
                        raise ValueError(f"{what} {name!r} is unavailable")
                    return deepcopy(source[name]), False
            parts = {key: expand(child) for key, child in value.items()}
            return {key: child for key, (child, _) in parts.items()}, any(
                deferred for _, deferred in parts.values()
            )
        if isinstance(value, list):
            items = [expand(child) for child in value]
            return [child for child, _ in items], any(deferred for _, deferred in items)
        return value, False

    expanded = {name: expand(value) for name, value in leaf.args.items()}
    return (
        {name: value for name, (value, _) in expanded.items()},
        {name for name, (_, deferred) in expanded.items() if deferred},
    )


def validate_tree(
    tree: object,
    registry: ActionRegistry,
    *,
    inputs: dict[str, JsonValue] | None = None,
    reserved_outputs: Collection[str] = (),
) -> Node:
    """Validate the tree, registered leaves and references before running any handler."""
    node = parse_tree(tree)
    if inputs is not None:
        inputs = validate_inputs(inputs)
    declared: set[str] = set()

    def validate(current: Node, path: str, available: set[str]) -> set[str]:
        if isinstance(current, Composite):
            combined: set[str] = set()
            for index, child in enumerate(current.children):
                scope = available if isinstance(current, Parallel) else available | combined
                combined.update(validate(child, f"{path}.children[{index}]", scope))
            return combined
        if isinstance(current, Decorator):
            return validate(current.child, f"{path}.child", available)
        try:
            entry = registry.resolve(current.name, current.type)
            args, deferred = resolve_args(current, inputs, {}, known_outputs=available)
            entry.preflight_args(args, deferred)
            if isinstance(current, Action) and current.save_as is not None:
                if current.save_as in reserved_outputs:
                    raise ValueError(f"Output {current.save_as!r} belongs to another assignment")
                if current.save_as in declared:
                    raise ValueError(f"Output name {current.save_as!r} is declared more than once")
                declared.add(current.save_as)
                return {current.save_as}
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        return set()

    validate(node, "root", set())
    return node
