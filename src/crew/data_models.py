"""Contracts shared by collection queries and behavior-tree data transformations."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

type DataPath = Annotated[
    list[str | Annotated[int, Field(ge=0, le=2**63 - 1)]], Field(max_length=32)
]
type Scalar = str | int | float | bool | None
type CollectionName = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"\S")]

MAX_COLLECTION_ROWS = 10_000


class DataArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class DataFilter(DataArgs):
    path: DataPath
    comparison: Literal["eq", "ne", "lt", "le", "gt", "ge"] = "eq"
    value: Scalar

    @field_validator("value")
    @classmethod
    def check_ordered_value(cls, value: Scalar, info: ValidationInfo) -> Scalar:
        if info.data.get("comparison") in {"lt", "le", "gt", "ge"} and (
            value is None or isinstance(value, bool)
        ):
            raise ValueError("Ordered comparisons require a number or string")
        return value


class SortField(DataArgs):
    path: DataPath
    descending: bool = False


class CollectionWrite(DataArgs):
    collection: CollectionName
    records: Annotated[list[dict[str, JsonValue]], Field(max_length=MAX_COLLECTION_ROWS)]


class CollectionQuery(DataArgs):
    collection: CollectionName
    where: Annotated[list[DataFilter], Field(max_length=32)] = Field(default_factory=list)
    order_by: Annotated[list[SortField], Field(max_length=16)] = Field(default_factory=list)
    limit: Annotated[int, Field(ge=1, le=MAX_COLLECTION_ROWS)] = 100
    offset: Annotated[int, Field(ge=0, le=2**63 - 1)] = 0
