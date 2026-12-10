"""Action catalog, invocation state, and channel messages in embedded SurrealDB."""

import asyncio
import json
import math
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TypedDict
from uuid import uuid7

from openai import APIError
from pydantic import JsonValue
from surrealdb import AsyncSurreal, Null, RecordID

from crew.checkpoints import SurrealCheckpointSaver
from crew.data_models import CollectionQuery, CollectionWrite, DataPath
from crew.embeddings import Embedder

_ACTION_FIELDS = "provider_id, name, description, input_schema, output_schema"
_SAVED_TREE_FIELDS = "name, description, input_schema, output_schema, tree"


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


def _decode_tree(row: dict[str, Any]) -> dict[str, Any]:
    row["tree"] = json.loads(row["tree"])
    return _decode_action(row)


def _collection_value(value: Any, *, writing: bool) -> Any:
    if writing:
        if value is None:
            # The SDK maps Python None to NONE. JSON null needs SurrealDB NULL.
            return Null
        if type(value) is int and not -(2**63) <= value < 2**63:
            if abs(value) >= 2**96:
                raise ValueError(
                    "Collection integers outside SurrealDB's decimal range need strings"
                )
            return Decimal(value)
    else:
        if value is Null:
            return None
        if isinstance(value, Decimal):
            return int(value)
    if isinstance(value, dict):
        return {key: _collection_value(item, writing=writing) for key, item in value.items()}
    if isinstance(value, list):
        return [_collection_value(item, writing=writing) for item in value]
    return value


def _unit_vector(vector: list[float]) -> tuple[float, ...]:
    norm = math.hypot(*vector)
    return tuple(value / norm for value in vector) if norm else ()


class Storage:
    """Own the embedded database and coordinate in-process write transactions."""

    def __init__(self, embedder: Embedder, *, url: str = "mem://") -> None:
        if type(embedder.dimension) is not int or embedder.dimension < 1:
            raise ValueError("Embedding dimension must be a positive integer")
        self._embedder = embedder
        if url.startswith("surrealkv://"):
            Path(url.removeprefix("surrealkv://")).parent.mkdir(parents=True, exist_ok=True)
        self._db = AsyncSurreal(url)
        self._write_lock = asyncio.Lock()
        self._local_vectors: dict[str, tuple[float, ...]] = {}
        self._local_vector_lock = asyncio.Lock()

    def checkpointer(self) -> SurrealCheckpointSaver:
        """Create a LangGraph saver using this instance's database connection."""
        return SurrealCheckpointSaver(self._db, self._write_lock)

    async def __aenter__(self) -> Self:
        await self._db.connect()
        try:
            await self._db.use("crew", "runtime")
            await self._db.query(
                "DEFINE TABLE IF NOT EXISTS crew_provider SCHEMALESS;"
                "DEFINE TABLE IF NOT EXISTS crew_action SCHEMALESS;"
                "DEFINE TABLE IF NOT EXISTS crew_invocation SCHEMALESS;"
                "DEFINE TABLE IF NOT EXISTS crew_channel_message SCHEMALESS;"
                "DEFINE TABLE IF NOT EXISTS crew_collection_record SCHEMALESS;"
                "DEFINE INDEX IF NOT EXISTS crew_collection_name ON crew_collection_record"
                " FIELDS collection;"
                "DEFINE INDEX IF NOT EXISTS crew_invocation_queue ON crew_invocation"
                " FIELDS provider_id, status, created_at;"
                "DEFINE INDEX IF NOT EXISTS crew_channel_queue ON crew_channel_message"
                " FIELDS channel;"
                "DEFINE INDEX IF NOT EXISTS crew_action_semantics ON crew_action FIELDS embedding"
                f" HNSW DIMENSION {self._embedder.dimension} DIST COSINE TYPE F32;"
            )
            await self._db.query(
                "UPDATE crew_invocation SET status = 'failed', error = 'Crew restarted'"
                " WHERE status IN ['pending', 'running'];"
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
        rows = await self._read(
            f"SELECT {_ACTION_FIELDS} FROM crew_action WHERE tree = NONE ORDER BY name"
        )
        return [_decode_action(row) for row in rows]

    async def action(self, name: str) -> dict[str, Any] | None:
        row = await self._read(
            f"SELECT {_ACTION_FIELDS} FROM ONLY $action", action=RecordID("crew_action", name)
        )
        return _decode_action(row) if row is not None else None

    async def save_tree(self, definition: dict[str, Any]) -> None:
        """Index an immutable tree under the same namespace as provider actions."""
        name = definition["name"]
        (vector,) = await self._embedder.embed([definition["description"]])
        self._check_vector(vector)
        if not any(vector):
            raise ValueError(f"Description for {name!r} could not be embedded")

        action = RecordID("crew_action", name)
        row = {
            "name": name,
            "description": definition["description"],
            "input_schema": _encode_json(definition["input_schema"]),
            "output_schema": _encode_json(definition["output_schema"]),
            "tree": _encode_json(definition["tree"]),
            "embedding": vector,
        }
        async with self._write_lock:
            if await self.action(name) is not None:
                raise ValueError(f"Action {name!r} is already registered")
            await self._read("CREATE $action CONTENT $row", action=action, row=row)

    async def saved_tree(self, name: str) -> dict[str, Any] | None:
        row = await self._read(
            f"SELECT {_SAVED_TREE_FIELDS} FROM ONLY $action WHERE tree != NONE",
            action=RecordID("crew_action", name),
        )
        return _decode_tree(row) if row is not None else None

    async def saved_trees(self) -> list[dict[str, Any]]:
        rows = await self._read(
            f"SELECT {_SAVED_TREE_FIELDS} FROM crew_action WHERE tree != NONE ORDER BY name"
        )
        return [_decode_tree(row) for row in rows]

    async def search(self, query: str, *, limit: int) -> list[dict[str, Any]]:
        matches, _ = await self.search_with_local(query, limit=limit)
        return matches

    async def search_with_local(
        self,
        query: str,
        *,
        limit: int,
        descriptions: Iterable[str] = (),
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Score catalog and local descriptions against the same query embedding."""
        if not query.strip() or type(limit) is not int or limit < 1:
            raise ValueError("Search requires a nonempty query and a positive limit")
        if not await self._read("SELECT VALUE id FROM crew_action LIMIT 1"):
            return [], {}
        vector = await self._embedder.embed_query(query)
        self._check_vector(vector)
        if not any(vector):
            return [], {}

        matches = await self._read(
            f"SELECT {_ACTION_FIELDS}, vector::distance::knn() AS distance"
            f" FROM crew_action WHERE embedding <|{limit},{max(64, limit)}|> $vector"
            " ORDER BY distance, name",
            vector=vector,
        )
        for match in matches:
            match["score"] = 1.0 - match.pop("distance")
        try:
            local = await self._score_local(vector, descriptions) if matches else {}
        except APIError:
            # Catalog retrieval already succeeded, so retain its valid results.
            local = {}
        return [_decode_action(match) for match in matches], local

    async def _score_local(
        self, query: list[float], descriptions: Iterable[str]
    ) -> dict[str, float]:
        unique = tuple(dict.fromkeys(descriptions))
        if not unique:
            return {}
        async with self._local_vector_lock:
            missing = [
                description for description in unique if description not in self._local_vectors
            ]
            if missing:
                embeddings = await self._embedder.embed(missing)
                new = {}
                for description, vector in zip(missing, embeddings, strict=True):
                    self._check_vector(vector)
                    new[description] = _unit_vector(vector)
                self._local_vectors.update(new)
        unit_query = _unit_vector(query)
        return {
            description: max(-1.0, min(1.0, math.sumprod(unit_query, vector)))
            for description in unique
            if (vector := self._local_vectors[description])
        }

    async def append_collection(self, request: CollectionWrite) -> int:
        """Append a batch of JSON objects to a single collection atomically."""
        if not request.records:
            return 0
        async with self._write_lock:
            rows = [
                {
                    "id": RecordID("crew_collection_record", uuid7().hex),
                    "collection": request.collection,
                    "document": _collection_value(record, writing=True),
                }
                for record in request.records
            ]
            await self._read("INSERT INTO crew_collection_record $rows RETURN NONE", rows=rows)
        return len(rows)

    async def query_collection(self, request: CollectionQuery) -> list[dict[str, JsonValue]]:
        """Execute a bounded, parameterized query within the specified collection."""
        params: dict[str, Any] = {
            "collection": request.collection,
            "limit": request.limit,
            "offset": request.offset,
        }
        fields = ["id", "document"]
        conditions = ["collection = $collection"]
        order = []

        def bind_path(path: DataPath, prefix: str) -> str:
            expression = "document"
            for index, part in enumerate(path):
                key = f"{prefix}_{index}"
                params[key] = part
                expression += f"[${key}]"
            return expression

        operators = {"eq": "=", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
        for index, criterion in enumerate(request.where):
            field = bind_path(criterion.path, f"filter_{index}")
            key = f"value_{index}"
            params[key] = _collection_value(criterion.value, writing=True)
            if criterion.comparison in {"eq", "ne"}:
                conditions.extend(
                    f"type::is_{kind}({field}) = false" for kind in ("none", "object", "array")
                )
            else:
                kind = "string" if isinstance(criterion.value, str) else "number"
                conditions.append(f"type::is_{kind}({field})")
            conditions.append(f"{field} {operators[criterion.comparison]} ${key}")

        for index, spec in enumerate(request.order_by):
            alias = f"sort_{index}"
            fields.append(f"{bind_path(spec.path, alias)} AS {alias}")
            order.append(f"{alias} {'DESC' if spec.descending else 'ASC'}")
        order.append("id ASC")

        rows = await self._read(
            f"SELECT {', '.join(fields)} FROM crew_collection_record"
            f" WHERE {' AND '.join(conditions)} ORDER BY {', '.join(order)}"
            " LIMIT $limit START $offset",
            **params,
        )
        return [_collection_value(row["document"], writing=False) for row in rows]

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
