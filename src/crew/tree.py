"""The behavior tree wire format and validation against registered leaves."""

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


class Condition(Leaf):
    type: Literal["condition"]


Node = Annotated[
    Sequence | Selector | Parallel | Inverter | Retry | Timeout | Action | Condition,
    Field(discriminator="type"),
]

_adapter: TypeAdapter[Node] = TypeAdapter(Node)


def tree_schema() -> dict:
    """Return the JSON Schema for one tree, with the root node at the top level."""
    return _adapter.json_schema()


def validate_tree(tree: object, registry: ActionRegistry) -> Node:
    """Validate every node and leaf argument before any handler can run."""
    node = _adapter.validate_python(tree)

    def validate(current: Node, path: str) -> None:
        if isinstance(current, Composite):
            for index, child in enumerate(current.children):
                validate(child, f"{path}.children[{index}]")
        elif isinstance(current, Decorator):
            validate(current.child, f"{path}.child")
        else:
            try:
                entry = registry.resolve(current.name, current.type)
                entry.parse_args(current.args)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc

    validate(node, "root")
    return node
