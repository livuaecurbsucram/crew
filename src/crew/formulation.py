"""Chat-facing preparation of behavior trees for later execution."""

from typing import Literal
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel, Field, JsonValue

from crew.planning import ActionSearch, TreeReviewer, build_planning_graph
from crew.planning.contracts import (
    ChatModel,
    ObjectiveMatches,
    PlannedTree,
    PlanningError,
    TreeReview,
)
from crew.registry import ActionRegistry


class FormulationResult(BaseModel):
    """A chat-ready answer, plus the structured information for execution."""

    status: Literal["ready", "needs_input", "unavailable"]
    summary: str
    inputs: dict[str, JsonValue] = Field(default_factory=dict)
    trees: list[PlannedTree] = Field(default_factory=list)
    matches: list[ObjectiveMatches] = Field(default_factory=list)
    reviews: list[TreeReview] = Field(default_factory=list)


async def formulate(
    plan: str,
    registry: ActionRegistry,
    *,
    model: ChatModel,
    search: ActionSearch,
    inputs: dict[str, JsonValue] | None = None,
    reviewer: TreeReviewer | None = None,
    concurrency: int = 4,
    search_limit: int = 6,
    max_attempts: int = 2,
    checkpointer: BaseCheckpointSaver | None = None,
) -> FormulationResult:
    """Resolve a chat request into trees that use the available action catalog."""
    values = {} if inputs is None else inputs
    if not plan.strip():
        return FormulationResult(
            status="needs_input",
            summary="What would you like Crew to do?",
            inputs=values,
        )

    graph = build_planning_graph(
        model,
        registry,
        search=search,
        reviewer=reviewer,
        search_limit=search_limit,
        max_attempts=max_attempts,
        checkpointer=checkpointer,
    )
    config: RunnableConfig = {"max_concurrency": concurrency}
    if checkpointer is not None:
        config["configurable"] = {"thread_id": f"plan:{uuid4().hex}"}
    try:
        result = await graph.ainvoke({"plan": plan, "inputs": values}, config=config)
    except PlanningError as exc:
        return FormulationResult(status="unavailable", summary=str(exc), inputs=values)
    if question := result.get("question"):
        return FormulationResult(status="needs_input", summary=question, inputs=values)

    trees = result["trees"]
    reviews = result.get("reviews", [])
    rejected = sum(not review["matches"] for review in reviews)
    if rejected:
        summary = "One or more proposed trees need revision. See the review explanations."
    elif len(trees) == 1:
        summary = "Prepared one behavior tree for execution."
    else:
        summary = f"Prepared {len(trees)} behavior trees for execution."
    return FormulationResult(
        status="unavailable" if rejected else "ready",
        summary=summary,
        inputs=values,
        trees=trees,
        matches=result.get("matches", []),
        reviews=reviews,
    )
