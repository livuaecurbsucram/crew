"""State and extension contracts for the planning graphs."""

from collections.abc import Awaitable, Callable, Sequence
from typing import NotRequired, TypedDict

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ConfigDict, Field, JsonValue

type ChatModel = Runnable[LanguageModelInput, BaseMessage]


class PlanningError(ValueError):
    """A planning stage returned data that could not be used."""


class PlannedTree(TypedDict):
    objective: str
    tree: dict[str, JsonValue]


class TreeReview(TypedDict):
    matches: bool
    explanation: str


type TreeReviewer = Callable[[Sequence[PlannedTree]], Awaitable[list[TreeReview]]]


class PlanInput(TypedDict):
    plan: str


class PlanOutput(TypedDict):
    trees: list[PlannedTree]
    reviews: NotRequired[list[TreeReview]]


class WorkerInput(TypedDict):
    index: int
    objective: str


class Candidate(PlannedTree):
    index: int


class WorkerOutput(TypedDict):
    candidates: list[Candidate]


class AssignmentList(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    assignments: list[str] = Field(min_length=1)


class TreeReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    matches: bool
    explanation: str = Field(min_length=1)
