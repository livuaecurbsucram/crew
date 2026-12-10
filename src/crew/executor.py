"""Asynchronous behavior tree execution and its structured result."""

import asyncio
from typing import Literal, Self

from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from crew.registry import ActionRegistry
from crew.tree import (
    Action,
    Condition,
    Inverter,
    Node,
    Parallel,
    Retry,
    Selector,
    Sequence,
    Timeout,
    validate_tree,
)

type Status = Literal["success", "failure"]

_json_value: TypeAdapter[JsonValue] = TypeAdapter(JsonValue, config={"allow_inf_nan": False})


class NodeResult(BaseModel):
    node_type: str
    status: Status
    name: str | None = None
    output: JsonValue = None
    error: str | None = None
    children: list[Self] = Field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.status == "success"


class Executor:
    def __init__(self, registry: ActionRegistry) -> None:
        self.registry = registry

    async def execute(self, tree: object) -> NodeResult:
        return await self._run(validate_tree(tree, self.registry))

    async def _run(self, node: Node) -> NodeResult:
        match node:
            case Action() | Condition():
                return await self._leaf(node)
            case Sequence():
                return await self._serial(node, stop_on="failure")
            case Selector():
                return await self._serial(node, stop_on="success")
            case Parallel():
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(self._run(child)) for child in node.children]
                children = [task.result() for task in tasks]
                return self._result(node, all(child.succeeded for child in children), children)
            case Inverter():
                child = await self._run(node.child)
                return self._result(node, not child.succeeded, [child])
            case Retry():
                children = []
                for _ in range(node.attempts):
                    child = await self._run(node.child)
                    children.append(child)
                    if child.succeeded:
                        break
                return self._result(node, children[-1].succeeded, children)
            case Timeout():
                try:
                    async with asyncio.timeout(node.seconds):
                        child = await self._run(node.child)
                except TimeoutError:
                    return NodeResult(
                        node_type=node.type,
                        status="failure",
                        error=f"Timed out after {node.seconds:g}s",
                    )
                return self._result(node, child.succeeded, [child])

    async def _serial(self, node: Sequence | Selector, *, stop_on: Status) -> NodeResult:
        children = []
        for branch in node.children:
            child = await self._run(branch)
            children.append(child)
            if child.status == stop_on:
                break
        return self._result(node, children[-1].succeeded, children)

    async def _leaf(self, node: Action | Condition) -> NodeResult:
        entry = self.registry.resolve(node.name, node.type)
        try:
            value = await entry.handler(entry.parse_args(node.args))
            if isinstance(node, Condition) and type(value) is not bool:
                raise TypeError("A condition handler must return a boolean")
            output = _json_value.validate_python(value, strict=True)
        except Exception as exc:  # noqa: BLE001 - Plug-in failures are leaf results.
            return NodeResult(
                node_type=node.type,
                name=node.name,
                status="failure",
                error=f"{type(exc).__name__}: {exc}",
            )
        return NodeResult(
            node_type=node.type,
            name=node.name,
            status="failure" if value is False else "success",
            output=output,
        )

    @staticmethod
    def _result(node: Node, succeeded: bool, children: list[NodeResult]) -> NodeResult:
        return NodeResult(
            node_type=node.type,
            status="success" if succeeded else "failure",
            children=children,
        )
