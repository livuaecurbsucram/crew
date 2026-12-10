"""Reuse operator-authored trees through the embedded catalog and planner."""

import json

import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import run_server_async
from fastmcp_tasks import call_tool_task
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from mcp_types import LATEST_PROTOCOL_VERSION

from crew.builtins import default_registry
from crew.execution_graph import build_execution_graph, execute_tree
from crew.saved_trees import bind_saved_trees, save_tree
from crew.server import create_server
from crew.storage import Storage

_DESCRIPTION = "Calculate the total expenditure of two departments."
_ADD = {
    "type": "action",
    "name": "add",
    "args": {"left": {"$input": "first"}, "right": {"$input": "second"}},
    "save_as": "subtotal",
}
_INPUT_SCHEMA = {
    "type": "object",
    "properties": {"first": {"type": "integer"}, "second": {"type": "integer"}},
    "additionalProperties": False,
}
_NESTED = {
    "type": "action",
    "name": "department_total",
    "args": {"first": {"$input": "left_budget"}, "second": 7},
    "save_as": "reusable_total",
}


class FixedEmbedder:
    dimension = 2

    async def embed(self, texts):
        return [[1.0, 0.0] if "expenditure" in text else [0.0, 1.0] for text in texts]

    async def embed_query(self, text):
        (vector,) = await self.embed([text])
        return vector


@pytest.mark.anyio
async def test_saved_actions_survive_restart_and_keep_child_outputs_local(tmp_path):
    database = f"surrealkv://{tmp_path / 'store'}"
    async with Storage(FixedEmbedder(), url=database) as storage:
        registry = default_registry()
        definition = await save_tree(
            storage,
            registry,
            name="department_total",
            description=_DESCRIPTION,
            tree=_ADD,
            input_schema=_INPUT_SCHEMA,
        )
        bind_saved_trees(registry, await storage.saved_trees())
        await save_tree(
            storage,
            registry,
            name="department_report",
            description="Compute one report from the department total.",
            tree=_NESTED,
        )

    async with Storage(FixedEmbedder(), url=database) as storage:
        assert await storage.saved_tree("department_total") == definition.model_dump(mode="json")
        assert await storage.actions() == []
        (match,) = await storage.search("department expenditure", limit=1)
        assert match["name"] == "department_total"
        assert match["score"] == pytest.approx(1.0)
        assert match["input_schema"]["required"] == ["first", "second"]
        assert match["output_schema"]["properties"] == {"subtotal": {}}
        registry = default_registry()
        bind_saved_trees(registry, await storage.saved_trees())

    graph = build_execution_graph(registry)
    root = {
        "type": "sequence",
        "children": [
            {
                "type": "action",
                "name": "department_report",
                "args": {"left_budget": {"$input": "budget"}},
                "save_as": "report",
            },
            {"type": "action", "name": "echo", "args": {"text": "delivered"}, "save_as": "status"},
        ],
    }
    result = await execute_tree(graph, root, {"budget": 11})
    assert result.status == "success"
    assert result.outputs == {
        "report": {"reusable_total": {"subtotal": 18}},
        "status": "delivered",
    }


@pytest.mark.anyio
async def test_saved_actions_validate_names_inputs_and_output_contracts():
    async with Storage(FixedEmbedder()) as storage:
        registry = default_registry()
        with pytest.raises(ValueError, match="already registered"):
            await save_tree(storage, registry, name="add", description=_DESCRIPTION, tree=_ADD)
        with pytest.raises(ValueError, match="No registered action"):
            await save_tree(
                storage,
                registry,
                name="recursive",
                description=_DESCRIPTION,
                tree={"type": "action", "name": "recursive"},
            )
        with pytest.raises(ValueError, match="Required outputs are missing"):
            await save_tree(
                storage,
                registry,
                name="missing_output",
                description=_DESCRIPTION,
                tree=_ADD,
                output_schema={"type": "object", "required": ["missing"]},
            )
        await save_tree(
            storage,
            registry,
            name="department_total",
            description=_DESCRIPTION,
            tree=_ADD,
            input_schema=_INPUT_SCHEMA,
            output_schema={
                "type": "object",
                "properties": {"subtotal": {"type": "integer", "minimum": 0}},
                "required": ["subtotal"],
            },
        )
        with pytest.raises(ValueError, match="already registered"):
            await save_tree(
                storage, registry, name="department_total", description="Replacement", tree=_ADD
            )
        with pytest.raises(ValueError, match="already registered"):
            await storage.register(
                "provider",
                "token-hash",
                [{"name": "department_total", "description": "Factory", "input_schema": {}}],
            )
        bind_saved_trees(registry, await storage.saved_trees())

    graph = build_execution_graph(registry)
    action = {"type": "action", "name": "department_total", "save_as": "sum"}
    with pytest.raises(ValueError, match="required property"):
        await execute_tree(graph, {**action, "args": {"first": 8}})
    with pytest.raises(ValueError, match="integer"):
        await execute_tree(graph, {**action, "args": {"first": "8", "second": 2}})
    bad_output = await execute_tree(graph, {**action, "args": {"first": -8, "second": 2}})
    assert bad_output.status == "failure"
    assert bad_output.outputs == {}
    assert "minimum" in bad_output.error


@pytest.mark.anyio
async def test_operator_saves_then_formulates_and_executes_the_reusable_leaf():
    async def model(messages):
        payload = json.loads(messages[-1].text)
        if "plan" in payload:
            return AIMessage(
                content=json.dumps(
                    {
                        "assignments": [
                            {
                                "objective": "Calculate the requested department expenditure.",
                                "intents": ["calculate department expenditure"],
                            }
                        ]
                    }
                )
            )
        (entry,) = payload["catalog"]
        assert entry["name"] == "department_total"
        assert entry["arguments"]["required"] == ["first", "second"]
        return AIMessage(content=json.dumps(_NESTED))

    control_token = "saved-tree-test-control"
    server = create_server(
        embedder=FixedEmbedder(),
        planning_model=RunnableLambda(model),
        control_token=control_token,
        storage_url="mem://",
    )
    async with run_server_async(server, transport="streamable-http") as url:
        operator_transport = StreamableHttpTransport(url, headers={"Crew-Control": control_token})
        async with Client(operator_transport, mode=LATEST_PROTOCOL_VERSION) as operator:
            assert {"save_tree", "get_saved_tree"} <= {
                tool.name for tool in await operator.list_tools()
            }
            saved = await operator.call_tool(
                "save_tree",
                {"name": "department_total", "description": _DESCRIPTION, "tree": _ADD},
            )
            read = await operator.call_tool("get_saved_tree", {"name": "department_total"})
            assert read.structured_content == saved.structured_content

        async with Client(url, mode=LATEST_PROTOCOL_VERSION) as client:
            assert {"save_tree", "get_saved_tree"}.isdisjoint(
                tool.name for tool in await client.list_tools()
            )
            with pytest.raises(ToolError):
                await client.call_tool("get_saved_tree", {"name": "department_total"})
            formulation = await client.call_tool(
                "formulate",
                {"plan": "Calculate department expenditure.", "inputs": {"left_budget": 22}},
            )
            proposal = formulation.structured_content
            assert proposal["status"] == "ready"
            (candidate,) = proposal["trees"]
            task = await call_tool_task(
                client, "execute", {"tree": candidate["tree"], "inputs": proposal["inputs"]}
            )
            result = (await task.result()).structured_content
    assert result["outputs"] == {"reusable_total": {"subtotal": 29}}
