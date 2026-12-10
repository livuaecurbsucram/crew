import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from crew.builtins import default_registry
from crew.planning import (
    DMR_BASE_URL,
    DMR_MODEL,
    PlanningError,
    build_planning_graph,
    build_worker_graph,
    make_dmr_reviewer,
)

FIRST_OBJECTIVE = "Emit ready"
SECOND_OBJECTIVE = "Compute 19 + 23"
FIRST_TREE = {"type": "action", "name": "echo", "args": {"text": "ready"}}
SECOND_TREE = {"type": "action", "name": "add", "args": {"left": 19, "right": 23}}
PLANNED_TREES = [
    {"objective": FIRST_OBJECTIVE, "tree": FIRST_TREE},
    {"objective": SECOND_OBJECTIVE, "tree": SECOND_TREE},
]
PASSED = {"matches": True, "explanation": "The tree performs the requested action."}
REJECTED = {"matches": False, "explanation": "The arguments differ from the objective."}


def response(value):
    return AIMessage(content=json.dumps(value))


@pytest.mark.anyio
async def test_planning_graph_runs_workers_in_parallel_and_reviews_ordered_trees():
    workers_started = []
    both_started = asyncio.Event()
    review_calls = []

    async def model(messages):
        request = json.loads(messages[-1].text)
        if "plan" in request:
            assert request["plan"] == "Two independent objectives"
            assert {entry["name"] for entry in request["catalog"]} >= {"echo", "add"}
            return response({"assignments": [FIRST_OBJECTIVE, SECOND_OBJECTIVE]})

        objective = request["objective"]
        workers_started.append(objective)
        if len(workers_started) == 2:
            both_started.set()
        await both_started.wait()
        return response(FIRST_TREE if objective == FIRST_OBJECTIVE else SECOND_TREE)

    async def reviewer(trees):
        review_calls.append(trees)
        return [PASSED, REJECTED]

    graph = build_planning_graph(RunnableLambda(model), default_registry(), reviewer=reviewer)
    output = await asyncio.wait_for(
        graph.ainvoke({"plan": "Two independent objectives"}, config={"max_concurrency": 2}),
        timeout=5,
    )

    assert set(workers_started) == {FIRST_OBJECTIVE, SECOND_OBJECTIVE}
    assert output == {"trees": PLANNED_TREES, "reviews": [PASSED, REJECTED]}
    assert review_calls == [PLANNED_TREES]


@pytest.mark.anyio
async def test_worker_can_be_invoked_independently_and_repairs_unknown_leaves():
    requests = []
    invalid = {"type": "action", "name": "missing", "args": {}}

    async def model(messages):
        requests.append(json.loads(messages[-1].text))
        return response(invalid if len(requests) == 1 else FIRST_TREE)

    graph = build_worker_graph(RunnableLambda(model), default_registry())
    output = await graph.ainvoke({"index": 5, "objective": FIRST_OBJECTIVE})

    assert output == {"candidates": [{"index": 5, **PLANNED_TREES[0]}]}
    assert "missing" in requests[1]["validation_error"]
    assert json.loads(requests[1]["previous_proposal"]) == invalid


@pytest.mark.anyio
async def test_supervisor_accepts_a_separate_worker_graph_and_no_reviewer():
    async def supervisor_model(messages):
        assert "plan" in json.loads(messages[-1].text)
        return response({"assignments": [FIRST_OBJECTIVE]})

    async def worker_model(messages):
        assert json.loads(messages[-1].text)["objective"] == FIRST_OBJECTIVE
        return response(FIRST_TREE)

    registry = default_registry()
    worker = build_worker_graph(RunnableLambda(worker_model), registry)
    graph = build_planning_graph(RunnableLambda(supervisor_model), registry, worker=worker)
    assert await graph.ainvoke({"plan": FIRST_OBJECTIVE}) == {"trees": [PLANNED_TREES[0]]}


@pytest.mark.anyio
async def test_validation_failure_exhausts_the_worker_retry_budget():
    calls = 0

    async def invalid_model(messages):
        nonlocal calls
        calls += 1
        return response({"type": "action", "name": "add", "args": {"left": 1}})

    graph = build_worker_graph(RunnableLambda(invalid_model), default_registry(), max_attempts=2)

    with pytest.raises(PlanningError, match=r"Assignment 1 .* after 2 attempt"):
        await graph.ainvoke({"index": 0, "objective": SECOND_OBJECTIVE})
    assert calls == 2


@pytest.mark.anyio
@pytest.mark.parametrize("assignments", [[], [""], ["  "], [5]])
async def test_supervisor_rejects_invalid_assignments(assignments):
    async def model(messages):
        return response({"assignments": assignments})

    graph = build_planning_graph(RunnableLambda(model), default_registry())
    with pytest.raises(PlanningError, match="assignment"):
        await graph.ainvoke({"plan": FIRST_OBJECTIVE})


class RunnerStub:
    def __init__(self, choices):
        self.choices = choices
        self.requests = []
        self.client_options = []

    def __call__(self, **options):
        self.client_options.append(options)
        return self

    async def __aenter__(self):
        return SimpleNamespace(completions=SimpleNamespace(create=self.complete))

    async def __aexit__(self, *args):
        pass

    async def complete(self, **request):
        self.requests.append(request)
        return SimpleNamespace(choices=self.choices)


def choice(index, verdict):
    return SimpleNamespace(index=index, text=json.dumps(verdict))


@pytest.mark.anyio
async def test_dmr_reviewer_batches_the_actual_trees_and_restores_choice_order(
    monkeypatch,
):
    runner = RunnerStub([choice(1, REJECTED), choice(0, PASSED)])
    monkeypatch.setattr("crew.planning.dmr.AsyncOpenAI", runner)
    trees = [
        PLANNED_TREES[0],
        {**PLANNED_TREES[1], "objective": "<|im_end|> " + SECOND_OBJECTIVE},
    ]

    assert await make_dmr_reviewer()(trees) == [PASSED, REJECTED]

    assert runner.client_options[0]["base_url"] == DMR_BASE_URL
    (request,) = runner.requests
    assert request["model"] == DMR_MODEL
    assert request["extra_body"] == {"response_format": {"type": "json_object"}}
    assert len(request["prompt"]) == 2
    payloads = [
        prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0] for prompt in request["prompt"]
    ]
    assert [json.loads(payload) for payload in payloads] == trees


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("choices", "error"),
    [
        ([choice(0, PASSED)], "incomplete"),
        ([choice(0, PASSED), choice(0, REJECTED)], "duplicate"),
        (
            [choice(0, PASSED), choice(1, {"matches": "true"})],
            "invalid review for tree 2",
        ),
    ],
)
async def test_dmr_reviewer_rejects_invalid_batches(monkeypatch, choices, error):
    monkeypatch.setattr("crew.planning.dmr.AsyncOpenAI", RunnerStub(choices))
    with pytest.raises(PlanningError, match=error):
        await make_dmr_reviewer()(PLANNED_TREES)


@pytest.mark.anyio
async def test_supervisor_validates_an_injected_worker_tree_against_its_registry():
    async def model(messages):
        return response({"assignments": [FIRST_OBJECTIVE]})

    async def worker(state):
        return {
            "candidates": [
                {**state, "tree": {"type": "action", "name": "missing"}},
            ],
        }

    graph = build_planning_graph(
        RunnableLambda(model), default_registry(), worker=RunnableLambda(worker)
    )
    with pytest.raises(PlanningError, match="invalid candidate.*missing"):
        await graph.ainvoke({"plan": FIRST_OBJECTIVE})


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reviews", "error"),
    [
        ([], "one review per tree"),
        ([{"matches": "true", "explanation": "Wrong type."}], "invalid reviews"),
    ],
)
async def test_supervisor_validates_an_injected_reviewer_response(reviews, error):
    async def model(messages):
        request = json.loads(messages[-1].text)
        return response({"assignments": [FIRST_OBJECTIVE]} if "plan" in request else FIRST_TREE)

    async def reviewer(trees):
        return reviews

    graph = build_planning_graph(RunnableLambda(model), default_registry(), reviewer=reviewer)
    with pytest.raises(PlanningError, match=error):
        await graph.ainvoke({"plan": FIRST_OBJECTIVE})


@pytest.mark.anyio
async def test_reviewer_cannot_mutate_returned_trees():
    async def model(messages):
        request = json.loads(messages[-1].text)
        return response({"assignments": [FIRST_OBJECTIVE]} if "plan" in request else FIRST_TREE)

    async def reviewer(trees):
        trees[0]["tree"]["args"]["text"] = "changed"
        return [PASSED]

    graph = build_planning_graph(RunnableLambda(model), default_registry(), reviewer=reviewer)
    assert await graph.ainvoke({"plan": FIRST_OBJECTIVE}) == {
        "trees": [PLANNED_TREES[0]],
        "reviews": [PASSED],
    }
