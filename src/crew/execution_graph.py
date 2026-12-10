"""LangGraph entry point for named behavior tree inputs and outputs."""

from typing import NotRequired, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import Field, JsonValue

from crew.executor import Executor, NodeResult
from crew.registry import ActionRegistry
from crew.tree import Node, validate_inputs, validate_tree


class ExecutionInput(TypedDict):
    tree: object
    inputs: NotRequired[dict[str, JsonValue]]


class ExecutionOutput(TypedDict):
    result: NodeResult
    outputs: dict[str, JsonValue]


class ExecutionState(ExecutionInput, ExecutionOutput):
    node: Node


class ExecutionOutcome(NodeResult):
    """Tree result with the graph's named action outputs."""

    outputs: dict[str, JsonValue] = Field(default_factory=dict)


def build_execution_graph(
    registry: ActionRegistry,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph[ExecutionState, None, ExecutionInput, ExecutionOutput]:
    """Build a reusable graph for validated execution and named outputs."""
    executor = Executor(registry)

    def validate(state: ExecutionState) -> dict:
        inputs = validate_inputs(state.get("inputs", {}))
        node = validate_tree(state["tree"], registry, inputs=inputs)
        return {"node": node, "inputs": inputs}

    async def run_tree(state: ExecutionState) -> ExecutionOutput:
        result, outputs = await executor.execute_validated(state["node"], state["inputs"])
        return {"result": result, "outputs": outputs}

    graph = StateGraph(ExecutionState, input_schema=ExecutionInput, output_schema=ExecutionOutput)
    graph.add_node("validate", validate)
    graph.add_node("execute", run_tree)
    graph.add_edge(START, "validate")
    graph.add_edge("validate", "execute")
    graph.add_edge("execute", END)
    return graph.compile(name="crew_execution", checkpointer=checkpointer)


async def execute_tree(
    graph: CompiledStateGraph[ExecutionState, None, ExecutionInput, ExecutionOutput],
    tree: object,
    inputs: dict[str, JsonValue] | None = None,
    *,
    config: RunnableConfig | None = None,
) -> ExecutionOutcome:
    state = await graph.ainvoke({"tree": tree, "inputs": {} if inputs is None else inputs}, config)
    return ExecutionOutcome(**state["result"].model_dump(), outputs=state["outputs"])
