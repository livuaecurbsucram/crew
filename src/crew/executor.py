"""Asynchronous behavior tree execution and its structured result."""

import asyncio
from dataclasses import dataclass, field
from typing import Literal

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
    resolve_args,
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
    children: list[NodeResult] = Field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.status == "success"


@dataclass
class _ExecutionData:
    inputs: dict[str, JsonValue]
    outputs: dict[str, JsonValue] = field(default_factory=dict)

    def fork(self) -> _ExecutionData:
        # Handlers receive resolved copies, so branches can share earlier values.
        return _ExecutionData(self.inputs, self.outputs.copy())


class Executor:
    def __init__(self, registry: ActionRegistry) -> None:
        self.registry = registry

    async def execute(
        self, tree: object, *, inputs: dict[str, JsonValue] | None = None
    ) -> NodeResult:
        given = {} if inputs is None else inputs
        node = validate_tree(tree, self.registry, inputs=given)
        result, _ = await self.execute_validated(node, given)
        return result

    async def execute_validated(
        self, node: Node, inputs: dict[str, JsonValue]
    ) -> tuple[NodeResult, dict[str, JsonValue]]:
        """Run a validated tree and return its result and saved action outputs."""
        data = _ExecutionData(inputs)
        result = await self._run(node, data)
        return result, data.outputs

    async def _run(self, node: Node, data: _ExecutionData) -> NodeResult:
        match node:
            case Action() | Condition():
                return await self._leaf(node, data)
            case Sequence():
                return await self._serial(node, data, stop_on="failure")
            case Selector():
                return await self._serial(node, data, stop_on="success")
            case Parallel():
                branches = [data.fork() for _ in node.children]
                async with asyncio.TaskGroup() as group:
                    tasks = [
                        group.create_task(self._run(child, branch))
                        for child, branch in zip(node.children, branches, strict=True)
                    ]
                children = [task.result() for task in tasks]
                for branch in branches:
                    data.outputs.update(branch.outputs)
                return self._result(node, all(child.succeeded for child in children), children)
            case Inverter():
                child = await self._run(node.child, data)
                return self._result(node, not child.succeeded, [child])
            case Retry():
                children = []
                for _ in range(node.attempts):
                    attempt = data.fork()
                    child = await self._run(node.child, attempt)
                    children.append(child)
                    if child.succeeded:
                        data.outputs.update(attempt.outputs)
                        break
                return self._result(node, children[-1].succeeded, children)
            case Timeout():
                branch = data.fork()
                try:
                    async with asyncio.timeout(node.seconds):
                        child = await self._run(node.child, branch)
                except TimeoutError:
                    return NodeResult(
                        node_type=node.type,
                        status="failure",
                        error=f"Timed out after {node.seconds:g}s",
                    )
                data.outputs.update(branch.outputs)
                return self._result(node, child.succeeded, [child])

    async def _serial(
        self, node: Sequence | Selector, data: _ExecutionData, *, stop_on: Status
    ) -> NodeResult:
        children = []
        for branch in node.children:
            child = await self._run(branch, data)
            children.append(child)
            if child.status == stop_on:
                break
        return self._result(node, children[-1].succeeded, children)

    async def _leaf(self, node: Action | Condition, data: _ExecutionData) -> NodeResult:
        entry = self.registry.resolve(node.name, node.type)
        try:
            args, _ = resolve_args(node, data.inputs, data.outputs)
            value = await entry.handler(entry.parse_args(args))
            if isinstance(node, Condition) and type(value) is not bool:
                raise TypeError("A condition handler must return a boolean")
            output = _json_value.validate_python(value, strict=True)
            entry.validate_output(output)
        except Exception as exc:  # noqa: BLE001 - Plug-in failures are leaf results.
            return NodeResult(
                node_type=node.type,
                name=node.name,
                status="failure",
                error=f"{type(exc).__name__}: {exc}",
            )
        failed = value is False and entry.false_is_failure and not entry.is_external
        status: Status = "failure" if failed else "success"
        if status == "success" and isinstance(node, Action) and node.save_as is not None:
            data.outputs[node.save_as] = output
        return NodeResult(node_type=node.type, name=node.name, status=status, output=output)

    @staticmethod
    def _result(node: Node, succeeded: bool, children: list[NodeResult]) -> NodeResult:
        return NodeResult(
            node_type=node.type,
            status="success" if succeeded else "failure",
            children=children,
        )
