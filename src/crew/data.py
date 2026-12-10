"""Composable JSON transformations and queries available as behavior-tree actions."""

import operator
from typing import Annotated, Literal

from pydantic import Field, JsonValue

from crew.data_models import (
    CollectionQuery,
    CollectionWrite,
    DataArgs,
    DataFilter,
    DataPath,
    SortField,
)
from crew.registry import ActionRegistry
from crew.storage import Storage


class Get(DataArgs):
    op: Literal["get"]
    path: DataPath


class Filter(DataFilter):
    op: Literal["filter"]


class Sort(DataArgs):
    op: Literal["sort"]
    by: Annotated[list[SortField], Field(min_length=1, max_length=16)]


class CountBy(DataArgs):
    op: Literal["count_by"]
    path: DataPath


class Project(DataArgs):
    op: Literal["project"]
    fields: dict[str, DataPath]


class Take(DataArgs):
    op: Literal["take"]
    limit: Annotated[int, Field(ge=0)]


type TransformStep = Annotated[
    Get | Filter | Sort | CountBy | Project | Take, Field(discriminator="op")
]


class TransformArgs(DataArgs):
    value: JsonValue
    steps: Annotated[list[TransformStep], Field(min_length=1, max_length=32)]


class MissingPath(ValueError):
    """A JSON object key or list index is absent."""


def _get(value: JsonValue, path: DataPath) -> JsonValue:
    for part in path:
        if isinstance(value, dict) and isinstance(part, str) and part in value:
            value = value[part]
        elif isinstance(value, list) and isinstance(part, int) and part < len(value):
            value = value[part]
        else:
            raise MissingPath(f"No value at JSON path {path!r}")
    return value


def _scalar_key(value: JsonValue) -> tuple[int, int | float | str]:
    # Keep booleans distinct from numbers, while comparing integers and floats numerically.
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, (int, float)):
        return (2, value)
    if isinstance(value, str):
        return (3, value)
    raise ValueError("Expected a JSON scalar")


_COMPARE = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}


def _matches(value: JsonValue, step: DataFilter) -> bool:
    try:
        field = _get(value, step.path)
    except MissingPath:
        return False
    if isinstance(field, (dict, list)):
        return False
    field_key = _scalar_key(field)
    compare_key = _scalar_key(step.value)
    if step.comparison in {"eq", "ne"}:
        return _COMPARE[step.comparison](field_key, compare_key)
    return field_key[0] == compare_key[0] and _COMPARE[step.comparison](
        field_key[1], compare_key[1]
    )


def _count(values: list[JsonValue], path: DataPath) -> list[JsonValue]:
    groups: dict[tuple[int, int | float | str], tuple[JsonValue, int]] = {}
    for item in values:
        value = _get(item, path)
        key = _scalar_key(value)
        first_value, count = groups.get(key, (value, 0))
        groups[key] = (first_value, count + 1)
    return [{"value": value, "count": count} for value, count in groups.values()]


def _sort(values: list[JsonValue], fields: list[SortField]) -> list[JsonValue]:
    def sort_key(value: JsonValue, field: SortField) -> tuple[int, int | float | str]:
        return _scalar_key(_get(value, field.path))

    result = values.copy()
    for field in reversed(fields):
        result.sort(key=lambda value: sort_key(value, field), reverse=field.descending)
    return result


async def transform_data(args: TransformArgs) -> JsonValue:
    value = args.value
    for step in args.steps:
        if isinstance(step, Get):
            value = _get(value, step.path)
            continue
        if not isinstance(value, list):
            raise ValueError(f"Transformation {step.op!r} requires a JSON array")
        match step:
            case Filter():
                value = [item for item in value if _matches(item, step)]
            case Sort():
                value = _sort(value, step.by)
            case CountBy():
                value = _count(value, step.path)
            case Project():
                value = [
                    {key: _get(item, path) for key, path in step.fields.items()} for item in value
                ]
            case Take():
                value = value[: step.limit]
    return value


def register_data_actions(registry: ActionRegistry, storage: Storage) -> None:
    async def write_collection(args: CollectionWrite) -> dict[str, JsonValue]:
        count = await storage.append_collection(args)
        return {"collection": args.collection, "written": count}

    async def query_collection(args: CollectionQuery) -> list[dict[str, JsonValue]]:
        return await storage.query_collection(args)

    registry.register(
        "data_transform",
        "Transform JSON data with ordered steps. Get a nested field, filter or sort records, "
        "count occurrences by a field, project fields, or take the first results. Use path [] "
        "for the whole value and a path such as [0, 'address'] for a nested field.",
        TransformArgs,
        transform_data,
        false_is_failure=False,
    )
    registry.register(
        "collection_write",
        "Append JSON records, such as capture summaries, into a named SurrealDB collection.",
        CollectionWrite,
        write_collection,
    )
    registry.register(
        "collection_query",
        "Query stored datasets like packet capture summaries in a named SurrealDB collection "
        "using field filters, sorting, "
        "a result limit, and pagination. Returns an array of matching records.",
        CollectionQuery,
        query_collection,
    )
