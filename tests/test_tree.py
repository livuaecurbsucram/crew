import asyncio

import pytest
from pydantic import BaseModel, ValidationError

from crew.executor import Executor
from crew.registry import ActionRegistry
from crew.tree import tree_schema, validate_tree


class EmptyArgs(BaseModel):
    pass


class LabelArgs(BaseModel):
    label: str


class CountArgs(BaseModel):
    count: int


def action(name, **args):
    return {"type": "action", "name": name, "args": args}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("node_type", "labels", "visited", "status"),
    [
        ("sequence", ["yes", "no", "unreached"], ["yes", "no"], "failure"),
        ("sequence", ["yes", "also"], ["yes", "also"], "success"),
        ("selector", ["no", "yes", "unreached"], ["no", "yes"], "success"),
        ("selector", ["no", "neither"], ["no", "neither"], "failure"),
    ],
)
async def test_serial_nodes_run_in_order_and_short_circuit(node_type, labels, visited, status):
    registry = ActionRegistry()
    calls = []

    async def decide(args: LabelArgs) -> bool:
        calls.append(args.label)
        return args.label in {"yes", "also"}

    registry.register("decide", "Decide whether a label is accepted.", LabelArgs, decide)
    result = await Executor(registry).execute(
        {
            "type": node_type,
            "children": [action("decide", label=label) for label in labels],
        }
    )

    assert calls == visited
    assert result.status == status
    assert [child.output for child in result.children] == [
        label in {"yes", "also"} for label in visited
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("second_output", ["second", False])
async def test_parallel_leaves_overlap_and_results_preserve_tree_order(second_output):
    registry = ActionRegistry()
    first_started = asyncio.Event()
    second_finished = asyncio.Event()
    completed = []

    async def first(_args: EmptyArgs) -> str:
        first_started.set()
        await second_finished.wait()
        completed.append("first")
        return "first"

    async def second(_args: EmptyArgs) -> str | bool:
        await first_started.wait()
        completed.append("second")
        second_finished.set()
        return second_output

    registry.register("first", "Wait for the second branch.", EmptyArgs, first)
    registry.register("second", "Release the first branch.", EmptyArgs, second)
    result = await asyncio.wait_for(
        Executor(registry).execute(
            {"type": "parallel", "children": [action("first"), action("second")]}
        ),
        timeout=5,
    )

    assert completed == ["second", "first"]
    assert result.succeeded is (second_output is not False)
    assert [child.name for child in result.children] == ["first", "second"]
    assert [child.output for child in result.children] == ["first", second_output]


@pytest.mark.anyio
async def test_timeout_cancels_all_parallel_leaves_before_selector_fallback():
    registry = ActionRegistry()
    started = set()
    cancelled = set()
    recovery_observations = []

    async def block(args: LabelArgs) -> None:
        started.add(args.label)
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.add(args.label)

    async def recover(_args: EmptyArgs) -> str:
        recovery_observations.append(cancelled.copy())
        return "recovered"

    registry.register("block", "Wait for cancellation.", LabelArgs, block)
    registry.register("recover", "Recover after the timeout.", EmptyArgs, recover)
    timeout = {
        "type": "timeout",
        "seconds": 0.1,
        "child": {
            "type": "parallel",
            "children": [action("block", label="one"), action("block", label="two")],
        },
    }
    result = await asyncio.wait_for(
        Executor(registry).execute({"type": "selector", "children": [timeout, action("recover")]}),
        timeout=5,
    )

    assert started == cancelled == {"one", "two"}
    assert recovery_observations == [{"one", "two"}]
    timed_out, recovered = result.children
    assert timed_out.status == "failure"
    assert timed_out.error == "Timed out after 0.1s"
    assert recovered.output == "recovered"
    assert result.succeeded


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("succeed_on", "attempt_statuses"), [(3, [False, False, True]), (6, [False] * 4)]
)
async def test_retry_recovers_or_exhausts_its_attempts(succeed_on, attempt_statuses):
    registry = ActionRegistry()
    calls = 0

    async def fetch(_args: EmptyArgs) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary failure")
        return calls >= succeed_on

    registry.register("fetch", "Fetch a record.", EmptyArgs, fetch)
    result = await Executor(registry).execute(
        {"type": "retry", "attempts": 4, "child": action("fetch")}
    )

    assert result.succeeded is attempt_statuses[-1]
    assert result.children[0].error == "RuntimeError: temporary failure"
    assert [child.succeeded for child in result.children] == attempt_statuses
    assert calls == len(attempt_statuses)


@pytest.mark.anyio
@pytest.mark.parametrize("outcome", [True, False])
async def test_timeout_preserves_completed_condition_and_inverter_flips_its_status(
    outcome,
):
    registry = ActionRegistry()

    async def check(_args: EmptyArgs) -> bool:
        return outcome

    registry.register("check", "Return a boolean condition.", EmptyArgs, check, kind="condition")
    result = await Executor(registry).execute(
        {
            "type": "timeout",
            "seconds": 1.0,
            "child": {
                "type": "inverter",
                "child": {"type": "condition", "name": "check"},
            },
        }
    )

    (inverter,) = result.children
    (condition,) = inverter.children
    assert condition.output is outcome
    assert condition.succeeded is outcome
    assert inverter.succeeded is not outcome
    assert result.succeeded is inverter.succeeded
    assert result.error is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("kind", "value", "status", "error"),
    [
        ("action", False, "failure", None),
        ("action", 0, "success", None),
        ("action", None, "success", None),
        ("action", {"count": 0}, "success", None),
        ("action", {1}, "failure", "ValidationError"),
        (
            "condition",
            1,
            "failure",
            "TypeError: A condition handler must return a boolean",
        ),
    ],
)
async def test_leaf_result_checks_json_outputs_and_requires_boolean_conditions(
    kind, value, status, error
):
    registry = ActionRegistry()

    async def leaf(_args: EmptyArgs):
        return value

    registry.register("leaf", "Return a leaf result.", EmptyArgs, leaf, kind=kind)
    result = await Executor(registry).execute({"type": kind, "name": "leaf"})

    assert result.name == "leaf"
    assert result.status == status
    if error:
        assert result.error.startswith(error)
        assert result.output is None
    else:
        assert result.error is None
        assert result.output == value


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        (action("missing"), r"root\.children\[1\]\.child: No registered action"),
        (
            {"type": "condition", "name": "count"},
            r"root\.children\[1\]\.child: No registered condition",
        ),
        (action("count", count="1"), r"root\.children\[1\]\.child:.*CountArgs"),
        (action("count", count=1, unexpected=2), "Extra inputs are not permitted"),
        (action("count"), "Field required"),
    ],
)
async def test_validation_checks_even_unreachable_leaves_before_any_handler_runs(invalid, message):
    registry = ActionRegistry()
    calls = []

    async def record(args: CountArgs) -> int:
        calls.append(args.count)
        return args.count

    registry.register("count", "Record an integer.", CountArgs, record)
    tree = {
        "type": "selector",
        "children": [action("count", count=2), {"type": "inverter", "child": invalid}],
    }

    with pytest.raises(ValueError, match=message):
        await Executor(registry).execute(tree)
    assert calls == []


@pytest.mark.parametrize(
    "tree",
    [
        {"type": "pick"},
        {"type": "sequence", "children": []},
        {"type": "parallel", "children": [{}]},
        {"type": "inverter", "child": action("name"), "extra": True},
        {"type": "retry", "attempts": 0, "child": action("name")},
        {"type": "retry", "attempts": "2", "child": action("name")},
        {"type": "timeout", "seconds": float("inf"), "child": action("name")},
        {"type": "condition", "name": "", "args": {}},
    ],
)
def test_tree_wire_format_rejects_malformed_nodes(tree):
    with pytest.raises(ValidationError):
        validate_tree(tree, ActionRegistry())


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), float("-inf")])
def test_tree_rejects_nonfinite_numbers_in_nested_leaf_args(nonfinite):
    tree = {
        "type": "condition",
        "name": "equals",
        "args": {"left": {"nested": [nonfinite]}, "right": 0},
    }
    with pytest.raises(ValidationError, match="finite"):
        validate_tree(tree, ActionRegistry())


def test_tree_json_schema_publishes_recursive_discriminated_nodes():
    schema = tree_schema()
    node_types = {
        "action",
        "condition",
        "inverter",
        "parallel",
        "retry",
        "selector",
        "sequence",
        "timeout",
    }

    assert schema["discriminator"]["propertyName"] == "type"
    assert schema["discriminator"]["mapping"].keys() == node_types
    sequence = schema["$defs"]["Sequence"]["properties"]["children"]
    assert sequence["minItems"] == 1
    assert sequence["items"]["oneOf"] == schema["oneOf"]
    assert schema["$defs"]["Inverter"]["properties"]["child"]["oneOf"] == schema["oneOf"]


def test_registry_search_ranks_descriptions_and_returns_complete_contracts():
    registry = ActionRegistry()

    async def handle(_args: LabelArgs) -> bool:
        return True

    registry.register("a_repeat", "Repeat supplied text.", LabelArgs, handle)
    registry.register("b_repeat", "Repeat supplied text.", LabelArgs, handle)
    registry.register("format", "Normalize whitespace in supplied text.", LabelArgs, handle)
    registry.register(
        "valid",
        "Check that text has valid characters.",
        LabelArgs,
        handle,
        kind="condition",
    )
    registry.register("add", "Add two numbers.", LabelArgs, handle)

    hits = registry.search("NORMALIZE, whitespace text!")
    assert {hit["name"] for hit in hits} == {"a_repeat", "b_repeat", "format", "valid"}
    assert hits[0]["name"] == "format"
    assert hits[0]["description"] == "Normalize whitespace in supplied text."
    assert hits[0]["arguments"]["required"] == ["label"]
    assert hits[0]["arguments"]["properties"]["label"]["type"] == "string"
    assert [hit["score"] for hit in hits] == sorted((hit["score"] for hit in hits), reverse=True)
    assert next(hit for hit in hits if hit["name"] == "valid")["kind"] == "condition"
    assert registry.search("repeat", limit=1)[0]["name"] == "a_repeat"
    assert registry.search("unmatched") == []
