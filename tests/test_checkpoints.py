"""LangGraph state and pending writes through embedded SurrealDB."""

import asyncio
import operator
from typing import Annotated, TypedDict

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.serde.types import ERROR
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from crew.builtins import default_registry
from crew.execution_graph import build_execution_graph, execute_tree
from crew.executor import NodeResult
from crew.storage import Storage


class UnusedEmbedder:
    dimension = 2


@pytest.mark.anyio
async def test_checkpoint_resumes_parallel_graph_after_storage_restart(tmp_path):
    class State(TypedDict):
        results: Annotated[list[int], operator.add]

    seen = []
    value = 2**80

    def compile_graph(checkpointer):
        def fan_out(_state):
            return [Send("worker", {"value": value}), Send("worker", {"value": value + 1})]

        def worker(assignment):
            number = assignment["value"]
            if number == value + 1:
                number = interrupt({"approve": number})
            seen.append(number)
            return {"results": [number]}

        graph = StateGraph(State)
        graph.add_node("worker", worker)
        graph.add_conditional_edges(START, fan_out, ["worker"])
        graph.add_edge("worker", END)
        return graph.compile(checkpointer=checkpointer)

    url = f"surrealkv://{tmp_path / 'checkpoints'}"
    config = {"configurable": {"thread_id": "parallel"}}
    async with Storage(UnusedEmbedder(), url=url) as storage:
        checkpointer = storage.checkpointer()
        await checkpointer.setup()
        paused = await compile_graph(checkpointer).ainvoke({"results": []}, config)
        (request,) = paused["__interrupt__"]
        assert request.value == {"approve": value + 1}
        assert seen == [value]

    async with Storage(UnusedEmbedder(), url=url) as storage:
        checkpointer = storage.checkpointer()
        await checkpointer.setup()
        graph = compile_graph(checkpointer)
        snapshot = await graph.aget_state(config)
        assert snapshot.next == ("worker",)
        result = await graph.ainvoke(Command(resume=value + 2), config)

    assert seen == [value, value + 2]
    assert result["results"] == [value, value + 2]


@pytest.mark.anyio
async def test_checkpoint_write_retries_and_history():
    root = {"configurable": {"thread_id": "graph"}}
    subgraph = {"configurable": {"thread_id": "graph", "checkpoint_ns": "worker:child"}}
    start = {**empty_checkpoint(), "id": "01"}
    next_step = {**empty_checkpoint(), "id": "02"}
    async with Storage(UnusedEmbedder()) as storage:
        checkpointer = storage.checkpointer()
        await checkpointer.setup()
        first = await checkpointer.aput(root, start, {"source": "input", "step": -1}, {})
        second = await checkpointer.aput(first, next_step, {"source": "loop", "step": 0}, {})
        child = await checkpointer.aput(subgraph, start, {"source": "loop", "step": 0}, {})
        await asyncio.gather(
            checkpointer.aput_writes(second, [("result", [0])], "later", "2"),
            checkpointer.aput_writes(
                second, [("result", [1]), (ERROR, "first error")], "early", "1"
            ),
        )
        await checkpointer.aput_writes(
            second, [("result", [2]), (ERROR, "revised error")], "early", "1"
        )
        current = await checkpointer.aget_tuple(root)
        assert current.config == second
        assert current.parent_config == first
        assert current.pending_writes == [
            ("early", ERROR, "revised error"),
            ("early", "result", [1]),
            ("later", "result", [0]),
        ]
        assert (await checkpointer.aget_tuple(child)).pending_writes == []
        history = [
            row.config
            async for row in checkpointer.alist(root, filter={"source": "input"}, before=second)
        ]
        assert history == [first]
        assert [row.config async for row in checkpointer.alist(None, limit=1)] == [second]
        await checkpointer.adelete_thread("graph")
        assert await checkpointer.aget_tuple(root) is None
        assert [row async for row in checkpointer.alist(None)] == []


@pytest.mark.anyio
async def test_execution_checkpoint_round_trips_typed_tree_state_and_large_json_numbers():
    config = {"configurable": {"thread_id": "execution"}}
    value = 2**80
    tree = {
        "type": "action",
        "name": "add",
        "args": {"left": {"$input": "large"}, "right": 1},
        "save_as": "total",
    }
    async with Storage(UnusedEmbedder()) as storage:
        checkpointer = storage.checkpointer()
        await checkpointer.setup()
        graph = build_execution_graph(default_registry(), checkpointer=checkpointer)
        result = await execute_tree(graph, tree, {"large": value}, config=config)
        assert result.outputs == {"total": value + 1}
        data = (await checkpointer.aget_tuple(config)).checkpoint["channel_values"]
        assert isinstance(data["result"], NodeResult)
        assert data["result"].output == value + 1
