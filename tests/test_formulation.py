import json

import pytest
from fastmcp import Client
from fastmcp.utilities.tests import run_server_async
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from mcp_types import LATEST_PROTOCOL_VERSION

from crew.builtins import default_registry
from crew.formulation import formulate
from crew.server import create_server


def message(content: dict) -> AIMessage:
    return AIMessage(content=json.dumps(content))


@pytest.mark.anyio
async def test_formulate_searches_each_intent_and_repairs_out_of_scope_actions():
    registry = default_registry()
    catalog = {item["name"]: item for item in registry.catalog()}
    calls = []
    proposals = []
    reviewed = []
    requested = "Read my supplied note and return it. Separately, add thirteen and twenty."
    objectives = ["Echo the supplied note", "Add thirteen and twenty"]
    echo_tree = {
        "type": "action",
        "name": "echo",
        "args": {"text": {"$input": "note"}},
        "save_as": "returned_note",
    }
    add_tree = {
        "type": "action",
        "name": "add",
        "args": {"left": 13, "right": 20},
        "save_as": "sum",
    }

    async def search(query, *, limit):
        calls.append(query)
        assert limit > 1
        if query == "echo back text":
            return [
                {"name": "not_registered", "score": 1.0},
                {**catalog["echo"], "score": 0.9},
            ]
        if query == "send a copy of an input string":
            return [{**catalog["echo"], "score": 0.8}]
        assert query == "sum two integers"
        return [{**catalog["add"], "score": 0.7}]

    async def model(messages):
        request = json.loads(messages[-1].text)
        assert request["input_names"] == ["note"]
        assert "my message" not in messages[-1].text
        if "plan" in request:
            assert request["plan"] == requested
            assert "catalog" not in request
            return message(
                {
                    "assignments": [
                        {
                            "objective": objectives[0],
                            "intents": ["echo back text", "send a copy of an input string"],
                        },
                        {"objective": objectives[1], "intents": ["sum two integers"]},
                    ]
                }
            )
        proposals.append(request)
        assert request["plan_context"] == requested
        if request["objective"] == objectives[0]:
            assert [action["name"] for action in request["catalog"]] == ["echo"]
            if "previous_proposal" in request:
                assert "add" in request["validation_error"]
                return message(echo_tree)
            return message(add_tree)
        assert request["objective"] == objectives[1]
        assert [action["name"] for action in request["catalog"]] == ["add"]
        return message(add_tree)

    async def review(trees):
        reviewed.append(trees)
        return [{"matches": True, "explanation": "Matches the request."} for _ in trees]

    result = await formulate(
        requested,
        registry,
        inputs={"note": "my message"},
        model=RunnableLambda(model),
        search=search,
        reviewer=review,
    )

    assert result.status == "ready"
    assert result.inputs == {"note": "my message"}
    assert [entry["tree"] for entry in result.trees] == [echo_tree, add_tree]
    assert [match["objective"] for match in result.matches] == objectives
    assert [hit["actions"][0]["name"] for hit in result.matches[0]["intents"]] == ["echo", "echo"]
    assert result.matches[1]["intents"][0]["actions"][0]["score"] == 0.7
    (batch,) = reviewed
    assert [entry["tree"] for entry in batch] == [echo_tree, add_tree]
    assert [[action["name"] for action in entry["action_catalog"]] for entry in batch] == [
        ["echo"],
        ["add"],
    ]
    assert all(entry["plan_context"] == requested for entry in batch)
    assert len(proposals) == 3
    assert sorted(calls) == ["echo back text", "send a copy of an input string", "sum two integers"]


@pytest.mark.anyio
async def test_formulate_returns_a_chat_question_without_retrieval_or_review():
    async def model(_messages):
        return message({"question": "Which records should Crew process?"})

    async def unexpected(*_args, **_kwargs):
        pytest.fail("A clarification should stop before any other work")

    result = await formulate(
        "Process some records",
        default_registry(),
        model=RunnableLambda(model),
        search=unexpected,
        reviewer=unexpected,
    )
    assert result.status == "needs_input"
    assert result.summary == "Which records should Crew process?"
    assert result.trees == []
    assert result.matches == []


@pytest.mark.anyio
async def test_formulate_reports_an_unavailable_capability():
    async def model(messages):
        assert "plan" in json.loads(messages[-1].text)
        return message({"assignments": [{"objective": "paint a wall", "intents": ["apply paint"]}]})

    async def search(*_args, **_kwargs):
        return []

    result = await formulate(
        "Paint a wall",
        default_registry(),
        model=RunnableLambda(model),
        search=search,
    )
    assert result.status == "unavailable"
    assert "paint a wall" in result.summary
    assert result.trees == []


@pytest.mark.anyio
async def test_chat_client_receives_review_feedback_and_executable_tree_over_http():
    async def model(messages):
        request = json.loads(messages[-1].text)
        if "plan" in request:
            return message(
                {
                    "assignments": [
                        {"objective": "Echo a note", "intents": ["echo supplied text verbatim"]}
                    ]
                }
            )
        return message({"type": "action", "name": "echo", "args": {"text": {"$input": "note"}}})

    async def review(trees):
        (candidate,) = trees
        assert candidate["action_catalog"][0]["name"] == "echo"
        return [{"matches": False, "explanation": "The request requires a named output."}]

    server = create_server(planning_model=RunnableLambda(model), reviewer=review)
    async with run_server_async(server, transport="streamable-http") as url:
        async with Client(url, mode=LATEST_PROTOCOL_VERSION) as chat:
            result = await chat.call_tool(
                "formulate",
                {"plan": "Echo my note and save it as greeting", "inputs": {"note": "hello"}},
            )
    response = result.structured_content
    assert response["status"] == "unavailable"
    assert "need revision" in response["summary"]
    assert response["reviews"][0]["explanation"] == "The request requires a named output."
    assert response["trees"][0]["tree"]["args"] == {"text": {"$input": "note"}}


@pytest.mark.anyio
async def test_formulate_keeps_transitive_output_consumers_in_one_tree():
    registry = default_registry()
    intermediate = {"$output": "subtotal"}
    total = {"$output": "total"}
    chain = {
        "type": "sequence",
        "children": [
            {
                "type": "action",
                "name": "add",
                "args": {"left": 1, "right": 2},
                "save_as": "subtotal",
            },
            {
                "type": "action",
                "name": "add",
                "args": {"left": intermediate, "right": 1},
                "save_as": "total",
            },
            {"type": "condition", "name": "equals", "args": {"left": total, "right": 4}},
        ],
    }
    separate = {"type": "action", "name": "echo", "args": {"text": "hello"}}

    async def model(messages):
        request = json.loads(messages[-1].content)
        if "plan" in request:
            return message(
                {
                    "assignments": [
                        {
                            "objective": "Calculate subtotal",
                            "intents": ["first addition"],
                            "produces": ["subtotal"],
                        },
                        {"objective": "Echo hello", "intents": ["echo text"]},
                        {
                            "objective": "Add one",
                            "intents": ["second addition"],
                            "consumes": ["subtotal"],
                            "produces": ["total"],
                        },
                        {
                            "objective": "Verify total",
                            "intents": ["equality check"],
                            "consumes": ["total"],
                        },
                    ]
                }
            )
        if request["objective"] == "Echo hello":
            return message(separate)
        assert request["objective"].splitlines() == [
            "Calculate subtotal",
            "Add one",
            "Verify total",
        ]
        return message(chain)

    async def search(intent, *, limit):
        name = {
            "first addition": "add",
            "second addition": "add",
            "echo text": "echo",
            "equality check": "equals",
        }[intent]
        return [{"name": name}]

    result = await formulate(
        "Compute and verify the total. Separately echo hello.",
        registry,
        model=RunnableLambda(model),
        search=search,
    )
    assert [entry["tree"] for entry in result.trees] == [chain, separate]


@pytest.mark.anyio
async def test_workers_using_the_same_action_repair_cross_assignment_output_duplication():
    names = ["first_value", "second_value"]
    leaves = {
        name: {"type": "action", "name": "echo", "args": {"text": name}, "save_as": name}
        for name in names
    }
    repaired = []

    async def model(messages):
        request = json.loads(messages[-1].text)
        if "plan" in request:
            return message(
                {
                    "assignments": [
                        {"objective": name, "intents": ["echo a value"], "produces": [name]}
                        for name in names
                    ]
                }
            )
        name = request["objective"]
        other = next(n for n in names if n != name)
        assert request["output_scope"] == {"assigned": [name], "other_assignments": [other]}
        if name == names[0]:
            if "validation_error" not in request:
                return message({"type": "sequence", "children": list(leaves.values())})
            assert (
                "Output 'second_value' belongs to another assignment" in request["validation_error"]
            )
            repaired.append(name)
        return message(leaves[name])

    async def search(_intent, *, limit):
        return [{"name": "echo"}]

    result = await formulate(
        "Save two independent echoes as first_value and second_value.",
        default_registry(),
        model=RunnableLambda(model),
        search=search,
    )
    assert repaired == ["first_value"]
    assert [entry["tree"] for entry in result.trees] == list(leaves.values())
