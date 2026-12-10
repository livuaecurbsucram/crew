"""State and extension contracts for the planning graphs."""

from collections.abc import Awaitable, Callable, Sequence
from typing import NotRequired, Protocol, TypedDict

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

type ChatModel = Runnable[LanguageModelInput, BaseMessage]


class PlanningError(ValueError):
    """A planning stage returned data that could not be used."""


class PlannedTree(TypedDict):
    objective: str
    tree: dict[str, JsonValue]


class TreeReview(TypedDict):
    matches: bool
    explanation: str


class ReviewTarget(PlannedTree):
    action_catalog: NotRequired[list[dict[str, JsonValue]]]
    plan_context: NotRequired[str]


type TreeReviewer = Callable[[Sequence[ReviewTarget]], Awaitable[list[TreeReview]]]


class ActionSearch(Protocol):
    async def __call__(self, query: str, *, limit: int) -> list[dict[str, JsonValue]]: ...


class IntentMatches(TypedDict):
    intent: str
    actions: list[dict[str, JsonValue]]


class ObjectiveMatches(TypedDict):
    objective: str
    intents: list[IntentMatches]


class PlanInput(TypedDict):
    plan: str
    inputs: NotRequired[dict[str, JsonValue]]


class PlanOutput(TypedDict):
    trees: list[PlannedTree]
    reviews: NotRequired[list[TreeReview]]
    matches: NotRequired[list[ObjectiveMatches]]
    question: NotRequired[str]


class WorkerInput(TypedDict):
    index: int
    objective: str
    inputs: NotRequired[dict[str, JsonValue]]
    matches: NotRequired[list[IntentMatches]]
    plan_context: NotRequired[str]


class Candidate(PlannedTree):
    index: int


class WorkerOutput(TypedDict):
    candidates: list[Candidate]


class AssignmentList(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    assignments: list[str] = Field(min_length=1)


class SearchAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    objective: str = Field(min_length=1)
    intents: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def check_intents(self) -> SearchAssignment:
        if any(not intent for intent in self.intents):
            raise ValueError("Every search intent must contain text")
        return self


class SearchAssignments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    assignments: list[SearchAssignment] = Field(default_factory=list)
    question: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_response(self) -> SearchAssignments:
        if bool(self.assignments) == bool(self.question):
            raise ValueError("Return assignments or a clarification question")
        return self


class TreeReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    matches: bool
    explanation: str = Field(min_length=1)
