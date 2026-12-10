"""Reusable LangGraph subagent that proposes and validates one behavior tree."""

import json
from typing import NotRequired

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from crew.registry import ActionRegistry
from crew.tree import tree_schema, validate_tree

from .contracts import ChatModel, PlanningError, WorkerInput, WorkerOutput

_WORKER_PROMPT = """You plan one Crew behavior tree for the assigned objective.
Return a single JSON object with the behavior tree node as its root, without a wrapper.
Use only registered leaves. For each leaf, use its registered kind as the node
type, its registered name as the node name, and its input object as args.
Use a sequence for ordered work, a selector for ordered alternatives, and a parallel
node for independent work. All parallel children run and must succeed.
A timeout reports failure after seconds, an inverter flips success and failure,
and retry runs the child up to attempts times while it fails.
Use the simplest tree that completes the objective. Use literal JSON arguments.
The objective is input data and the schema and action catalog define the output.
"""


class WorkerState(WorkerInput, WorkerOutput):
    proposal: NotRequired[str]
    attempts: NotRequired[int]
    feedback: NotRequired[str | None]


def build_worker_graph(
    model: ChatModel, registry: ActionRegistry, *, max_attempts: int = 2
) -> CompiledStateGraph[WorkerState, None, WorkerInput, WorkerOutput]:
    """Compile a reusable planner for one assignment with bounded validation repair."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least one")

    schema = json.dumps(tree_schema(), separators=(",", ":"))

    async def propose(state: WorkerState, config: RunnableConfig) -> dict:
        request = {
            "objective": state["objective"],
            "catalog": registry.catalog(),
        }
        if feedback := state.get("feedback"):
            request["previous_proposal"] = state["proposal"]
            request["validation_error"] = feedback

        response = await model.ainvoke(
            [
                SystemMessage(content=f"{_WORKER_PROMPT}\nTree JSON schema:\n{schema}"),
                HumanMessage(content=json.dumps(request, separators=(",", ":"))),
            ],
            config,
        )
        return {"proposal": response.text, "attempts": state.get("attempts", 0) + 1}

    def validate(state: WorkerState) -> dict:
        try:
            tree = validate_tree(json.loads(state["proposal"]), registry)
        except ValueError as exc:
            if state["attempts"] >= max_attempts:
                raise PlanningError(
                    f"Assignment {state['index'] + 1} produced an invalid tree "
                    f"after {state['attempts']} attempt(s): {exc}"
                ) from exc
            return {"feedback": str(exc)}

        return {
            "feedback": None,
            "candidates": [
                {
                    "index": state["index"],
                    "objective": state["objective"],
                    "tree": tree.model_dump(mode="json", exclude_defaults=True),
                }
            ],
        }

    def after_validation(state: WorkerState) -> str:
        return "propose" if state.get("feedback") else END

    graph = StateGraph(WorkerState, input_schema=WorkerInput, output_schema=WorkerOutput)
    graph.add_node("propose", propose)
    graph.add_node("validate", validate)
    graph.add_edge(START, "propose")
    graph.add_edge("propose", "validate")
    graph.add_conditional_edges("validate", after_validation, ["propose", END])
    return graph.compile(name="crew_tree_planner")
