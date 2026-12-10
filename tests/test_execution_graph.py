import asyncio

import pytest

from crew.builtins import default_registry
from crew.execution_graph import build_execution_graph, execute_tree
from crew.registry import ActionRegistry, external_schema_validator


def action(name, args=None, *, save_as=None):
    node = {"type": "action", "name": name, "args": args or {}}
    if save_as is not None:
        node["save_as"] = save_as
    return node


@pytest.mark.anyio
async def test_graph_forwards_named_inputs_and_merges_parallel_outputs():
    graph = build_execution_graph(default_registry())
    tree = {
        "type": "sequence",
        "children": [
            {
                "type": "parallel",
                "children": [
                    action("add", {"left": {"$input": "start"}, "right": 2}, save_as="left"),
                    action("add", {"left": {"$input": "start"}, "right": 3}, save_as="right"),
                ],
            },
            action(
                "add",
                {"left": {"$output": "left"}, "right": {"$output": "right"}},
                save_as="total",
            ),
        ],
    }

    first, second = await asyncio.gather(
        graph.ainvoke({"tree": tree, "inputs": {"start": 5}}),
        graph.ainvoke({"tree": tree, "inputs": {"start": 100}}),
    )

    assert first["outputs"] == {"left": 7, "right": 8, "total": 15}
    assert first["result"].children[1].output == 15
    assert second["outputs"] == {"left": 102, "right": 103, "total": 205}
    assert second["result"].children[1].output == 205

    public = (await execute_tree(graph, tree, {"start": 5})).model_dump()
    assert public["status"] == "success"
    assert public["outputs"] == first["outputs"]
    assert "outputs" not in public["children"][0]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("invalid", "expected"),
    [
        (
            action("add", {"left": {"$input": "unknown"}, "right": 2}),
            "Input 'unknown' is unavailable",
        ),
        (
            action("add", {"left": {"$output": "future"}, "right": 2}),
            "Output 'future' is not declared earlier",
        ),
        (
            action("add", {"left": {"$output": "first"}, "right": "wrong"}),
            "right: Input should be a valid integer",
        ),
        (action("echo", {"text": {"$output": 4}}), r"\$output requires a nonempty name"),
        (action("echo", {"text": "valid"}, save_as="first"), "declared more than once"),
        (
            {
                "type": "parallel",
                "children": [
                    action("echo", {"text": "sibling"}, save_as="sibling"),
                    action("echo", {"text": {"$output": "sibling"}}),
                ],
            },
            "Output 'sibling' is not declared earlier",
        ),
    ],
)
async def test_graph_rejects_bad_references_and_literal_arguments_before_effects(invalid, expected):
    registry = default_registry()
    calls = []

    async def record(_args):
        calls.append("called")
        return 7

    registry.register_external("record", "Record a value.", {"type": "object"}, record)
    tree = {
        "type": "sequence",
        "children": [action("record", save_as="first"), invalid],
    }

    with pytest.raises(ValueError, match=expected):
        await execute_tree(build_execution_graph(registry), tree)
    assert calls == []


@pytest.mark.anyio
async def test_registered_action_gets_nested_json_and_saves_false_as_output():
    registry = ActionRegistry()
    input_schema = {
        "type": "object",
        "properties": {
            "payload": {"type": "array", "items": {"$ref": "#/$defs/label"}},
        },
        "required": ["payload"],
        "additionalProperties": False,
        "$defs": {"label": {"type": "string"}},
    }
    calls = []

    async def dispatch(args):
        calls.append(args)
        return False

    registry.register_external(
        "check_flag",
        "Return a false data value.",
        input_schema,
        dispatch,
        output_schema={"type": "boolean"},
    )
    tree = action("check_flag", {"payload": [{"$input": "message"}]}, save_as="flag")
    graph = build_execution_graph(registry)

    result = await execute_tree(graph, tree, {"message": "checked"})

    assert result.succeeded
    assert result.outputs == {"flag": False}
    assert result.output is False
    assert calls == [{"payload": ["checked"]}]
    assert registry.catalog()[0]["output_schema"] == {"type": "boolean"}

    with pytest.raises(ValueError, match="JSON Schema validation failed"):
        await execute_tree(graph, tree, {"message": 123})
    assert calls == [{"payload": ["checked"]}]


@pytest.mark.anyio
async def test_external_schema_rejects_invalid_output_without_binding_it():
    async def dispatch(_args):
        return {"unexpected": "output"}

    registry = ActionRegistry()
    registry.register_external(
        "check",
        "Verify the supplied input.",
        {"type": "object"},
        dispatch,
        output_schema={"type": "boolean"},
    )

    result = await execute_tree(build_execution_graph(registry), action("check", save_as="flag"))
    assert result.status == "failure"
    assert "JSON Schema validation failed" in result.error
    assert result.outputs == {}


@pytest.mark.anyio
async def test_timeout_discards_partial_outputs_before_selector_fallback():
    graph = build_execution_graph(default_registry())
    tree = {
        "type": "selector",
        "children": [
            {
                "type": "timeout",
                "seconds": 0.08,
                "child": {
                    "type": "sequence",
                    "children": [
                        action("echo", {"text": "stale"}, save_as="partial"),
                        action("sleep", {"seconds": 5}),
                    ],
                },
            },
            action("echo", {"text": "fresh"}, save_as="fallback"),
        ],
    }
    result = await execute_tree(graph, tree)

    assert result.succeeded
    assert result.children[0].error == "Timed out after 0.08s"
    assert result.outputs == {"fallback": "fresh"}


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"x": {"$ref": "https://example.test/schema"}}},
        {"type": "object", "properties": {"x": {"$ref": "#/$defs/missing"}}},
        {"$schema": "https://example.test/meta-schema", "type": "object"},
        {"type": "not a type"},
        {"type": "array"},
    ],
)
def test_external_schema_rejects_remote_resolution_and_invalid_input_contracts(schema):
    with pytest.raises(ValueError):
        external_schema_validator(schema, require_object=True)
