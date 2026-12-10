"""Local and registered actions compete on the same semantic score."""

import asyncio

import httpx
import pytest
from openai import APIConnectionError

from crew.builtins import default_registry
from crew.data import register_data_actions
from crew.runtime import CrewRuntime
from crew.storage import Storage

_SHIPMENTS = "sort outgoing shipment tracking records"
_JSON = "sort and transform JSON data"
_PROVIDER_DESCRIPTION = "Rank outbound parcel tracking events by dispatch time."


class RankingEmbedder:
    dimension = 3

    def __init__(self):
        self.batches = []
        self.queries = []
        self.available = True
        self.document_embeddings_available = True

    async def embed(self, texts):
        if not self.document_embeddings_available:
            raise APIConnectionError(request=httpx.Request("POST", "http://localhost/embeddings"))
        self.batches.append(list(texts))
        return [
            [1.0, 0.0, 0.0]
            if text == _PROVIDER_DESCRIPTION
            else [0.0, 1.0, 0.0]
            if text.startswith("Transform JSON data")
            else [0.0, 0.0, 1.0]
            for text in texts
        ]

    async def embed_query(self, query):
        self.queries.append(query)
        if not self.available:
            raise APIConnectionError(request=httpx.Request("POST", "http://localhost/embeddings"))
        return [0.0, 1.0, 0.0] if query == _JSON else [1.0, 0.0, 0.0]


@pytest.mark.anyio
async def test_hybrid_search_keeps_specialized_external_and_relevant_local_results():
    embedder = RankingEmbedder()
    async with Storage(embedder) as storage:
        registry = default_registry()
        register_data_actions(registry, storage)
        runtime = CrewRuntime(registry, storage)
        await storage.register(
            "carrier",
            "token-hash",
            [
                {
                    "name": "package_order",
                    "description": _PROVIDER_DESCRIPTION,
                    "input_schema": {"type": "object"},
                },
            ],
        )

        assert registry.search(_SHIPMENTS, limit=1)[0]["name"] == "data_transform"
        initial, repeated = await asyncio.gather(
            runtime.search(_SHIPMENTS, limit=1), runtime.search(_SHIPMENTS, limit=1)
        )
        assert initial == repeated
        assert initial[0]["name"] == "package_order"
        assert embedder.queries == [_SHIPMENTS, _SHIPMENTS]
        local_descriptions = [
            description for batch in embedder.batches[1:] for description in batch
        ]
        assert len(local_descriptions) == len(set(local_descriptions))

        assert (await runtime.search(_JSON, limit=1))[0]["name"] == "data_transform"
        assert (await runtime.search("data_transform", limit=1))[0]["name"] == "data_transform"
        assert (await runtime.search("using data_transform", limit=1))[0][
            "name"
        ] == "data_transform"

        embedder.available = False
        assert await runtime.search(_JSON, limit=1) == registry.search(_JSON, limit=1)


@pytest.mark.anyio
async def test_local_only_search_does_not_require_embeddings():
    embedder = RankingEmbedder()
    async with Storage(embedder) as storage:
        registry = default_registry()
        register_data_actions(registry, storage)
        runtime = CrewRuntime(registry, storage)
        assert await runtime.search(_JSON, limit=1) == registry.search(_JSON, limit=1)
        assert embedder.batches == []
        assert embedder.queries == []


@pytest.mark.anyio
async def test_local_embedding_failure_retains_provider_matches():
    embedder = RankingEmbedder()
    async with Storage(embedder) as storage:
        registry = default_registry()
        register_data_actions(registry, storage)
        runtime = CrewRuntime(registry, storage)
        await storage.register(
            "carrier",
            "token-hash",
            [
                {
                    "name": "package_order",
                    "description": _PROVIDER_DESCRIPTION,
                    "input_schema": {"type": "object"},
                },
            ],
        )
        embedder.document_embeddings_available = False
        assert (await runtime.search(_SHIPMENTS, limit=1))[0]["name"] == "package_order"
        assert (await runtime.search("data_transform", limit=1))[0]["name"] == "data_transform"
