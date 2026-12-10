"""Run transformations and native collection queries through Crew behavior trees."""

import pytest

from crew.builtins import default_registry
from crew.data import register_data_actions
from crew.data_models import CollectionQuery, CollectionWrite
from crew.execution_graph import build_execution_graph, execute_tree
from crew.storage import Storage


class UnusedEmbedder:
    dimension = 3


@pytest.mark.anyio
async def test_collection_queries_scope_filters_and_paginate_in_surrealdb():
    large = {"uid": 2**80, "samples": [{"count": 8}], "ack": None}
    other = {"uid": 2, "samples": [{"count": 4}], "ack": True}
    missing = {"uid": 3, "samples": [{"count": 20}]}
    unrelated = {"uid": 4, "samples": [{"count": "20"}], "ack": False}
    exceptional_key = "report's [sample]; --"
    async with Storage(UnusedEmbedder()) as storage:
        collection = "analyst's notes; --"
        await storage.append_collection(
            CollectionWrite(
                collection=collection,
                records=[{**large, exceptional_key: "bound"}, other, missing, unrelated],
            )
        )
        await storage.append_collection(CollectionWrite(collection="other", records=[large]))

        ranked = await storage.query_collection(
            CollectionQuery.model_validate(
                {
                    "collection": collection,
                    "where": [{"path": ["samples", 0, "count"], "comparison": "ge", "value": 4}],
                    "order_by": [{"path": ["samples", 0, "count"], "descending": True}],
                    "offset": 1,
                    "limit": 2,
                }
            )
        )
        assert ranked == [{**large, exceptional_key: "bound"}, other]

        matched = await storage.query_collection(
            CollectionQuery.model_validate(
                {
                    "collection": collection,
                    "where": [
                        {"path": ["ack"], "value": None},
                        {"path": [exceptional_key], "value": "bound"},
                    ],
                }
            )
        )
        assert matched == [{**large, exceptional_key: "bound"}]
        wide_match = await storage.query_collection(
            CollectionQuery.model_validate(
                {
                    "collection": collection,
                    "where": [{"path": ["uid"], "comparison": "ge", "value": 2**80}],
                }
            )
        )
        assert wide_match == [{**large, exceptional_key: "bound"}]
        assert await storage.query_collection(CollectionQuery(collection="other")) == [large]
        assert await storage.query_collection(CollectionQuery(collection="absent")) == []


@pytest.mark.anyio
async def test_collection_records_survive_reopening_file_store(tmp_path):
    url = f"surrealkv://{tmp_path / 'data'}"
    records = [{"name": "capture", "packets": 25}]
    async with Storage(UnusedEmbedder(), url=url) as storage:
        await storage.append_collection(CollectionWrite(collection="archive", records=records))

    async with Storage(UnusedEmbedder(), url=url) as storage:
        assert await storage.query_collection(CollectionQuery(collection="archive")) == records


@pytest.mark.anyio
async def test_collection_result_feeds_multiple_transform_steps_in_a_tree():
    async with Storage(UnusedEmbedder()) as storage:
        registry = default_registry()
        register_data_actions(registry, storage)
        tree = {
            "type": "sequence",
            "children": [
                {
                    "type": "action",
                    "name": "collection_write",
                    "args": {"collection": "sample", "records": {"$input": "observations"}},
                },
                {
                    "type": "action",
                    "name": "collection_query",
                    "args": {"collection": "sample"},
                    "save_as": "observations",
                },
                {
                    "type": "action",
                    "name": "data_transform",
                    "args": {
                        "value": {"$output": "observations"},
                        "steps": [
                            {"op": "filter", "path": ["interface"], "value": "en0"},
                            {"op": "count_by", "path": ["address"]},
                            {"op": "sort", "by": [{"path": ["count"], "descending": True}]},
                            {
                                "op": "project",
                                "fields": {"address": ["value"], "packets": ["count"]},
                            },
                            {"op": "take", "limit": 1},
                            {"op": "get", "path": [0]},
                        ],
                    },
                    "save_as": "result",
                },
            ],
        }
        inputs = {
            "observations": [
                {"interface": "en0", "address": "192.0.2.3"},
                {"interface": "en0", "address": "192.0.2.7"},
                {"interface": "en1", "address": "192.0.2.3"},
                {"interface": "en0", "address": "192.0.2.7"},
            ]
        }
        result = await execute_tree(build_execution_graph(registry), tree, inputs)
        assert result.status == "success", result.model_dump()
        assert result.outputs["result"] == {"address": "192.0.2.7", "packets": 2}
        assert inputs["observations"][0] == {"interface": "en0", "address": "192.0.2.3"}


@pytest.mark.anyio
async def test_transform_can_publish_false_as_data():
    async with Storage(UnusedEmbedder()) as storage:
        registry = default_registry()
        register_data_actions(registry, storage)
        result = await execute_tree(
            build_execution_graph(registry),
            {
                "type": "action",
                "name": "data_transform",
                "args": {
                    "value": {"ack": False},
                    "steps": [{"op": "get", "path": ["ack"]}],
                },
                "save_as": "acknowledged",
            },
        )
    assert result.status == "success"
    assert result.outputs["acknowledged"] is False
