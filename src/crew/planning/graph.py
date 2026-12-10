"""LangGraph supervisor that delegates independent tree generation."""

import json
import operator
from copy import deepcopy
from typing import Annotated, NotRequired

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import TypeAdapter

from crew.registry import ActionRegistry
from crew.tree import validate_tree

from .contracts import (
    AssignmentList,
    Candidate,
    ChatModel,
    PlanInput,
    PlanningError,
    PlanOutput,
    TreeReviewer,
    TreeReviewResponse,
    WorkerInput,
    WorkerOutput,
)
from .worker import build_worker_graph

_SUPERVISOR_PROMPT = """Split the overall execution plan into independent assignments for
Crew behavior-tree planners. Use the supplied action catalog to understand their scope.
Give each worker a self-contained objective with the required literal values and
constraints. Keep dependent or ordered steps together inside one assignment.
Separate independent goals so the planners can work concurrently. Preserve the
order in which assignments first appear in the plan. Use one assignment if the
plan is indivisible. Return only a JSON object with one key, "assignments", whose
value is a nonempty array of objective strings. Do not write the trees yourself."""


class PlanningState(PlanInput, PlanOutput):
    assignments: NotRequired[list[str]]
    candidates: Annotated[list[Candidate], operator.add]


_candidates = TypeAdapter(list[Candidate])
_reviews = TypeAdapter(list[TreeReviewResponse])


def build_planning_graph(
    model: ChatModel,
    registry: ActionRegistry,
    *,
    worker: Runnable[WorkerInput, WorkerOutput] | None = None,
    reviewer: TreeReviewer | None = None,
) -> CompiledStateGraph[PlanningState, None, PlanInput, PlanOutput]:
    """Compile a supervisor with an injectable worker subgraph and batch reviewer."""
    planner = worker if worker is not None else build_worker_graph(model, registry)

    async def split(state: PlanningState, config: RunnableConfig) -> dict:
        plan = state["plan"].strip()
        if not plan:
            raise PlanningError("The execution plan is empty")
        response = await model.ainvoke(
            [
                SystemMessage(content=_SUPERVISOR_PROMPT),
                HumanMessage(
                    content=json.dumps(
                        {
                            "plan": plan,
                            "catalog": registry.catalog(),
                        },
                        separators=(",", ":"),
                    )
                ),
            ],
            config,
        )
        try:
            assignments = AssignmentList.model_validate_json(response.text).assignments
        except ValueError as exc:
            raise PlanningError(f"Supervisor produced invalid assignments: {exc}") from exc
        if any(not objective for objective in assignments):
            raise PlanningError("Supervisor produced an empty assignment")
        return {"assignments": assignments}

    def dispatch(state: PlanningState) -> list[Send]:
        return [
            Send("plan_tree", WorkerInput(index=index, objective=objective))
            for index, objective in enumerate(state["assignments"])
        ]

    def collect(state: PlanningState) -> dict:
        candidates = state["candidates"]
        if worker is not None:
            try:
                candidates = _candidates.validate_python(candidates, strict=True)
                for candidate in candidates:
                    validate_tree(candidate["tree"], registry)
            except ValueError as exc:
                raise PlanningError(
                    f"Injected planner returned an invalid candidate: {exc}"
                ) from exc

        candidates = sorted(candidates, key=lambda candidate: candidate["index"])
        expected = list(enumerate(state["assignments"]))
        actual = [(candidate["index"], candidate["objective"]) for candidate in candidates]
        if actual != expected:
            raise PlanningError("A worker did not return exactly one tree for its assignment")
        return {
            "trees": [
                {"objective": candidate["objective"], "tree": candidate["tree"]}
                for candidate in candidates
            ]
        }

    graph = StateGraph(PlanningState, input_schema=PlanInput, output_schema=PlanOutput)
    graph.add_node("split", split)
    graph.add_node("plan_tree", planner)
    graph.add_node("collect", collect)
    graph.add_edge(START, "split")
    graph.add_conditional_edges("split", dispatch, ["plan_tree"])
    graph.add_edge("plan_tree", "collect")

    if reviewer is None:
        graph.add_edge("collect", END)
    else:

        async def review(state: PlanningState) -> dict:
            reviews = await reviewer(deepcopy(state["trees"]))
            try:
                validated = _reviews.validate_python(reviews, strict=True)
            except ValueError as exc:
                raise PlanningError(f"The batch reviewer returned invalid reviews: {exc}") from exc
            if len(reviews) != len(state["trees"]):
                raise PlanningError("The batch reviewer did not return one review per tree")
            return {"reviews": [review.model_dump() for review in validated]}

        graph.add_node("review", review)
        graph.add_edge("collect", "review")
        graph.add_edge("review", END)

    return graph.compile(name="crew_planning")
