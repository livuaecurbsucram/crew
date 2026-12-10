"""Action catalog, invocation state, and channel messages in embedded SurrealDB."""

import asyncio
import json
import math
from types import TracebackType
from typing import Any, Self, TypedDict
from uuid import uuid7

from pydantic import JsonValue
from surrealdb import AsyncSurreal, RecordID

from crew.embeddings import Embedder

_ACTION_FIELDS = "provider_id, name, description, input_schema, output_schema"


class ChannelMessage(TypedDict):
    id: str
    channel: str
    value: JsonValue


def _encode_json(value: Any) -> str:
    # SQL's native integer type cannot represent every JSON integer.
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _decode_action(row: dict[str, Any]) -> dict[str, Any]:
    row["input_schema"] = json.loads(row["input_schema"])
    if row.get("output_schema") is not None:
        row["output_schema"] = json.loads(row["output_schema"])
    return row


class Storage:
    """Own the embedded database and coordinate in-process write transactions."""

    def __init__(self, embedder: Embedder) -> None:
        if type(embedder.dimension) is not int or embedder.dimension < 1:
            raise ValueError("Embedding dimension must be a positive integer")
        self._embedder = embedder
        self._db = AsyncSurreal("mem://")
        self._write_lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        await self._db.connect()
        try:
            await self._db.use("crew", "runtime")
            await self._db.query(
                "DEFINE TABLE crew_provider SCHEMALESS;"
                "DEFINE TABLE crew_action SCHEMALESS;"
                "DEFINE TABLE crew_invocation SCHEMALESS;"
                "DEFINE TABLE crew_channel_message SCHEMALESS;"
                "DEFINE INDEX crew_invocation_queue ON crew_invocation"
                " FIELDS provider_id, status, created_at;"
                "DEFINE INDEX crew_channel_queue ON crew_channel_message FIELDS channel;"
                "DEFINE INDEX crew_action_semantics ON crew_action FIELDS embedding"
                f" HNSW DIMENSION {self._embedder.dimension} DIST COSINE TYPE F32;"
            )
        except BaseException:
            await self._db.close()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._db.close()

    async def _read(self, query: str, **params: Any) -> Any:
        return await self._db.query(query, params).first()

    def _check_vector(self, vector: list[float]) -> None:
        if len(vector) != self._embedder.dimension or any(
            not math.isfinite(component) for component in vector
        ):
            raise ValueError("Embedding must be finite and match the configured dimension")

    async def register(
        self, provider_id: str, token_hash: str, actions: list[dict[str, Any]]
    ) -> None:
        """Atomically register a provider and its named actions."""
        names = [action["name"] for action in actions]
        if not names or len(names) != len(set(names)):
            raise ValueError("Provider registration requires distinct action names")

        embeddings = await self._embedder.embed([action["description"] for action in actions])
        rows = []
        for action, vector in zip(actions, embeddings, strict=True):
            self._check_vector(vector)
            if not any(vector):
                raise ValueError(f"Description for {action['name']!r} could not be embedded")
            output_schema = action.get("output_schema")
            rows.append(
                {
                    "name": action["name"],
                    "description": action["description"],
                    "input_schema": _encode_json(action["input_schema"]),
                    "output_schema": _encode_json(output_schema)
                    if output_schema is not None
                    else None,
                    "id": RecordID("crew_action", action["name"]),
                    "provider_id": provider_id,
                    "embedding": vector,
                }
            )

        async with self._write_lock:
            if await self.token_hash(provider_id) is not None:
                raise ValueError(f"Provider {provider_id!r} is already registered")
            duplicates = await self._read(
                "SELECT VALUE name FROM crew_action WHERE id IN $ids",
                ids=[row["id"] for row in rows],
            )
            if duplicates:
                raise ValueError(f"Actions already registered: {', '.join(sorted(duplicates))}")
            await self._db.query(
                "BEGIN;"
                "CREATE $provider SET token_hash = $token_hash;"
                "INSERT INTO crew_action $rows;"
                "COMMIT;",
                {
                    "provider": RecordID("crew_provider", provider_id),
                    "token_hash": token_hash,
                    "rows": rows,
                },
            )

    async def token_hash(self, provider_id: str) -> str | None:
        return await self._read(
            "SELECT VALUE token_hash FROM ONLY $provider",
            provider=RecordID("crew_provider", provider_id),
        )

    async def actions(self) -> list[dict[str, Any]]:
        rows = await self._read(f"SELECT {_ACTION_FIELDS} FROM crew_action ORDER BY name")
        return [_decode_action(row) for row in rows]

    async def action(self, name: str) -> dict[str, Any] | None:
        row = await self._read(
            f"SELECT {_ACTION_FIELDS} FROM ONLY $action", action=RecordID("crew_action", name)
        )
        return _decode_action(row) if row is not None else None

    async def search(self, query: str, *, limit: int) -> list[dict[str, Any]]:
        if not query.strip() or type(limit) is not int or limit < 1:
            raise ValueError("Search requires a nonempty query and a positive limit")
        if not await self._read("SELECT VALUE id FROM crew_action LIMIT 1"):
            return []
        vector = await self._embedder.embed_query(query)
        self._check_vector(vector)
        if not any(vector):
            return []

        matches = await self._read(
            f"SELECT {_ACTION_FIELDS}, vector::distance::knn() AS distance"
            f" FROM crew_action WHERE embedding <|{limit},{max(64, limit)}|> $vector"
            " ORDER BY distance, name",
            vector=vector,
        )
        for match in matches:
            match["score"] = 1.0 - match.pop("distance")
        return [_decode_action(match) for match in matches]

    async def enqueue_channel(self, channel: str, value: JsonValue) -> ChannelMessage:
        encoded = _encode_json(value)
        async with self._write_lock:
            # UUIDv7 preserves insertion order, including writes in the same millisecond.
            id = uuid7().hex
            await self._read(
                "CREATE $id SET channel = $channel, value = $value",
                id=RecordID("crew_channel_message", id),
                channel=channel,
                value=encoded,
            )
        return {"id": id, "channel": channel, "value": json.loads(encoded)}

    async def pop_channel(self, channel: str) -> ChannelMessage | None:
        async with self._write_lock:
            rows = await self._read(
                "DELETE (SELECT VALUE id FROM crew_channel_message WHERE channel = $channel"
                " ORDER BY id LIMIT 1) RETURN BEFORE",
                channel=channel,
            )
        if not rows:
            return None
        row = rows[0]
        return {"id": row["id"].id, "channel": channel, "value": json.loads(row["value"])}

    async def enqueue(
        self, provider_id: str, action: str, inputs: dict, *, invocation_id: str | None = None
    ) -> str:
        owner = await self._read(
            "SELECT VALUE provider_id FROM ONLY $action",
            action=RecordID("crew_action", action),
        )
        if owner != provider_id:
            raise ValueError(f"Provider {provider_id!r} does not own action {action!r}")

        invocation_id = invocation_id or uuid7().hex
        async with self._write_lock:
            await self._db.query(
                "CREATE $id SET provider_id = $provider_id, action = $action, input = $input,"
                " status = 'pending', created_at = time::now()",
                {
                    "id": RecordID("crew_invocation", invocation_id),
                    "provider_id": provider_id,
                    "action": action,
                    "input": _encode_json(inputs),
                },
            )
        return invocation_id

    async def claim(self, provider_id: str) -> dict[str, Any] | None:
        async with self._write_lock:
            pending = await self._read(
                "SELECT id, action, input, created_at FROM crew_invocation"
                " WHERE provider_id = $provider_id AND status = 'pending'"
                " ORDER BY created_at, id LIMIT 1",
                provider_id=provider_id,
            )
            if not pending:
                return None
            item = pending[0]
            await self._db.query("UPDATE $id SET status = 'running'", {"id": item["id"]})
            return {
                "id": item["id"].id,
                "action": item["action"],
                "input": json.loads(item["input"]),
            }

    async def invocation(self, provider_id: str, id: str) -> dict[str, Any] | None:
        rows = await self._read(
            "SELECT action, status, output, error FROM $id WHERE provider_id = $provider_id",
            id=RecordID("crew_invocation", id),
            provider_id=provider_id,
        )
        if not rows:
            return None
        row = rows[0]
        status = row["status"]
        payload = {"action": row["action"], "status": status}
        if status == "completed":
            payload["output"] = json.loads(row["output"])
        elif status == "failed":
            payload["error"] = row["error"]
        return payload

    async def complete(self, provider_id: str, id: str, result: dict) -> bool:
        """Store exactly one output or error for an invocation claimed by its provider."""
        if result.keys() == {"output"}:
            values = {"status": "completed", "output": _encode_json(result["output"])}
        elif result.keys() == {"error"} and isinstance(result["error"], str):
            values = {"status": "failed", **result}
        else:
            raise ValueError("Completion requires an output or an error")

        async with self._write_lock:
            updated = await self._read(
                "UPDATE $id MERGE $values WHERE provider_id = $provider_id AND status = 'running'"
                " RETURN VALUE id",
                id=RecordID("crew_invocation", id),
                provider_id=provider_id,
                values=values,
            )
            return bool(updated)

    async def cancel(self, provider_id: str, id: str) -> None:
        async with self._write_lock:
            await self._db.query(
                "UPDATE $id SET status = 'cancelled' WHERE provider_id = $provider_id"
                " AND status IN ['pending', 'running']",
                {"id": RecordID("crew_invocation", id), "provider_id": provider_id},
            )
