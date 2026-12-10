"""The dynamic action catalog and queue against the embedded SurrealDB engine."""

import asyncio
from collections.abc import Sequence

import pytest

from crew.storage import Storage

_SCHEMAS = {
    "input_schema": {"type": "object", "properties": {"message": {"default": None}}},
    "output_schema": {"type": ["object", "null"]},
}


class TestEmbedder:
    __test__ = False
    dimension = 3

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            {
                "phrase classifier": [1.0, 0.0, 0.0],
                "assign a category": [0.99, 0.01, 0.0],
                "sleep timer": [0.0, 1.0, 0.0],
            }.get(text, [0.0, 0.0, 1.0])
            for text in texts
        ]

    async def embed_query(self, text: str) -> list[float]:
        (vector,) = await self.embed([text])
        return vector


def action(name: str, description: str) -> dict:
    return {"name": name, "description": description, **_SCHEMAS}


@pytest.mark.anyio
async def test_empty_catalog_search_does_not_load_embedding_model():
    class UnavailableEmbedder:
        dimension = 256

        async def embed(self, texts: Sequence[str]) -> list[list[float]]:
            pytest.fail(f"Empty catalog attempted to embed {texts!r}")

        async def embed_query(self, text: str) -> list[float]:
            pytest.fail(f"Empty catalog attempted to embed {text!r}")

    async with Storage(UnavailableEmbedder()) as store:
        assert await store.search("find an action", limit=3) == []


@pytest.mark.anyio
async def test_action_catalog_searches_embedded_vectors():
    async with Storage(TestEmbedder()) as store:
        assert await store.search("assign a category", limit=3) == []
        await store.register(
            "notes",
            "hash-one",
            [action("category", "phrase classifier"), action("pause", "sleep timer")],
        )
        assert await store.token_hash("notes") == "hash-one"
        assert await store.token_hash("missing") is None
        assert await store.action("missing") is None
        assert await store.action("category") == {
            "provider_id": "notes",
            **action("category", "phrase classifier"),
        }
        assert await store.actions() == [
            {"provider_id": "notes", **action("category", "phrase classifier")},
            {"provider_id": "notes", **action("pause", "sleep timer")},
        ]
        results = await store.search("assign a category", limit=2)
        assert [match["name"] for match in results] == ["category", "pause"]
        assert results[0]["score"] > results[1]["score"]
        assert "embedding" not in results[0]
        assert "token_hash" not in results[0]
        assert [row["name"] for row in await store.search("assign a category", limit=1)] == [
            "category"
        ]

    async with Storage(TestEmbedder()) as fresh:
        assert await fresh.actions() == []
        assert await fresh.token_hash("notes") is None


@pytest.mark.anyio
async def test_duplicate_name_cannot_partially_register_provider():
    async with Storage(TestEmbedder()) as store:
        await store.register("original", "a", [action("existing", "default")])
        with pytest.raises(ValueError, match="existing"):
            await store.register(
                "new",
                "b",
                [action("would_be_new", "sleep timer"), action("existing", "replacement")],
            )
        with pytest.raises(ValueError, match="already registered"):
            await store.register("original", "b", [action("would_be_new", "sleep timer")])
        assert await store.token_hash("new") is None
        assert await store.token_hash("original") == "a"
        assert [row["name"] for row in await store.actions()] == ["existing"]


@pytest.mark.anyio
async def test_storage_restart_preserves_catalog_and_settles_abandoned_invocations(tmp_path):
    url = f"surrealkv://{tmp_path / 'restart'}"
    async with Storage(TestEmbedder(), url=url) as store:
        await store.register("provider", "hash", [action("work", "phrase classifier")])
        running = await store.enqueue("provider", "work", {})
        assert (await store.claim("provider"))["id"] == running
        pending = await store.enqueue("provider", "work", {})

    async with Storage(TestEmbedder(), url=url) as store:
        assert await store.token_hash("provider") == "hash"
        assert (await store.search("assign a category", limit=1))[0]["name"] == "work"
        assert await store.claim("provider") is None
        for identifier in (running, pending):
            assert await store.invocation("provider", identifier) == {
                "action": "work",
                "status": "failed",
                "error": "Crew restarted",
            }
        fresh = await store.enqueue("provider", "work", {})
        assert (await store.claim("provider"))["id"] == fresh


@pytest.mark.anyio
async def test_invocation_claim_is_exclusive_and_actions_are_owner_scoped():
    async with Storage(TestEmbedder()) as store:
        await store.register("owner", "a", [action("work", "sleep timer")])
        await store.register("other", "b", [action("unrelated", "phrase classifier")])
        with pytest.raises(ValueError, match="does not own"):
            await store.enqueue("other", "work", {"message": "wrong provider"})

        payload = {"message": {"value": None}, "words": ["first", None], "enabled": False}
        job = await store.enqueue("owner", "work", payload, invocation_id="known-id")
        assert job == "known-id"
        assert await store.invocation("owner", job) == {"action": "work", "status": "pending"}
        assert await store.invocation("other", job) is None
        assert await store.claim("other") is None
        assert not await store.complete("owner", job, {"output": "not yet claimed"})
        assert not await store.complete("other", job, {"output": "wrong provider"})
        await store.cancel("other", job)
        claimed = await asyncio.gather(*(store.claim("owner") for _ in range(8)))
        assert claimed.count(None) == 7
        assert {"id": job, "action": "work", "input": payload} in claimed
        assert await store.invocation("owner", job) == {"action": "work", "status": "running"}
        result = {"count": 0, "list": [False, None]}
        assert await store.complete("owner", job, {"output": result})
        assert not await store.complete("owner", job, {"output": "duplicate"})
        await store.cancel("owner", job)
        assert await store.invocation("owner", job) == {
            "action": "work",
            "status": "completed",
            "output": result,
        }


@pytest.mark.anyio
async def test_pending_and_running_cancellation_and_terminal_failure():
    async with Storage(TestEmbedder()) as store:
        await store.register("provider", "hash", [action("run", "phrase classifier")])
        cancelled_pending = await store.enqueue("provider", "run", {})
        await store.cancel("provider", cancelled_pending)
        assert await store.claim("provider") is None
        assert await store.invocation("provider", cancelled_pending) == {
            "action": "run",
            "status": "cancelled",
        }

        cancelled_running = await store.enqueue("provider", "run", {})
        failed = await store.enqueue("provider", "run", {})
        completed = await store.enqueue("provider", "run", {})
        assert (await store.claim("provider"))["id"] == cancelled_running
        await store.cancel("provider", cancelled_running)
        assert not await store.complete("provider", cancelled_running, {"output": None})
        assert await store.invocation("provider", cancelled_running) == {
            "action": "run",
            "status": "cancelled",
        }

        assert (await store.claim("provider"))["id"] == failed
        assert await store.complete("provider", failed, {"error": "could not process input"})
        assert await store.invocation("provider", failed) == {
            "action": "run",
            "status": "failed",
            "error": "could not process input",
        }

        assert (await store.claim("provider"))["id"] == completed
        assert await store.complete("provider", completed, {"output": None})
        assert await store.invocation("provider", completed) == {
            "action": "run",
            "status": "completed",
            "output": None,
        }


@pytest.mark.anyio
async def test_schemas_and_invocation_round_trip_large_json_integers():
    large = 2**80 + 314
    action_spec = {
        "name": "process_amount",
        "description": "phrase classifier",
        "input_schema": {
            "type": "object",
            "properties": {"amount": {"type": "integer", "minimum": large}},
        },
        "output_schema": {"anyOf": [{"type": "integer", "maximum": -large}, {"const": None}]},
    }
    inputs = {"amount": large, "metadata": {"optional": None}}
    output = [-large, None]
    async with Storage(TestEmbedder()) as store:
        await store.register("provider", "hash", [action_spec])
        expected_row = {"provider_id": "provider", **action_spec}
        assert await store.action("process_amount") == expected_row
        assert await store.actions() == [expected_row]
        (match,) = await store.search("assign a category", limit=1)
        assert match.pop("score") > 0
        assert match == expected_row

        invocation_id = await store.enqueue("provider", "process_amount", inputs)
        assert await store.claim("provider") == {
            "id": invocation_id,
            "action": "process_amount",
            "input": inputs,
        }
        assert await store.complete("provider", invocation_id, {"output": output})
        assert await store.invocation("provider", invocation_id) == {
            "action": "process_amount",
            "status": "completed",
            "output": output,
        }
