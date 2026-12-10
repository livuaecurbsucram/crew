"""Persist asynchronous LangGraph checkpoints in Crew's embedded SurrealDB."""

from asyncio import Lock
from collections.abc import AsyncIterator, Sequence
from typing import Any, get_args

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Interrupt, Send
from surrealdb import AsyncSurrealConnection, RecordID

from crew.executor import NodeResult
from crew.tree import Node

_MODELS = {model.__name__: model for model in (*get_args(get_args(Node)[0]), NodeResult)}
_SNAPSHOT = "crew_checkpoint"
_WRITES = "crew_checkpoint_write"


class _CheckpointSerializer(JsonPlusSerializer):
    """Extend typed serialization for Crew JSON integers outside MsgPack's range."""

    def dumps_typed(self, obj: Any) -> tuple[str, bytes]:
        try:
            return super().dumps_typed(obj)
        except TypeError:
            # Keep the ordinary wire format for all values the standard codec supports.
            _, data = super().dumps_typed(self._encode_wide(obj))
            return "crew-wide", data

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        kind, body = data
        if kind == "crew-wide":
            return self._decode_wide(super().loads_typed(("msgpack", body)))
        return super().loads_typed(data)

    def _encode_wide(self, obj: Any) -> list:
        try:
            kind, body = super().dumps_typed(obj)
        except TypeError:
            if type(obj) is int:
                return ["integer", str(obj)]
            if isinstance(obj, dict):
                return [
                    "mapping",
                    [
                        [self._encode_wide(key), self._encode_wide(value)]
                        for key, value in obj.items()
                    ],
                ]
            if type(obj) in (list, tuple):
                return [type(obj).__name__, [self._encode_wide(item) for item in obj]]
            if isinstance(obj, Send):
                return [
                    "send",
                    obj.node,
                    self._encode_wide(obj.arg),
                    self._encode_wide(obj.timeout),
                ]
            if isinstance(obj, Interrupt):
                return [
                    "interrupt",
                    self._encode_wide(obj.value),
                    obj.id,
                    self._encode_wide(obj.response_schema),
                ]
            if type(obj) is _MODELS.get(type(obj).__name__):
                return ["model", type(obj).__name__, self._encode_wide(obj.model_dump())]
            raise
        return ["typed", kind, body]

    def _decode_wide(self, data: list) -> Any:
        match data:
            case ["integer", value]:
                return int(value)
            case ["mapping", items]:
                return {self._decode_wide(key): self._decode_wide(value) for key, value in items}
            case ["list", items]:
                return [self._decode_wide(item) for item in items]
            case ["tuple", items]:
                return tuple(self._decode_wide(item) for item in items)
            case ["send", node, arg, timeout]:
                return Send(node, self._decode_wide(arg), timeout=self._decode_wide(timeout))
            case ["interrupt", value, id, schema]:
                return Interrupt(
                    self._decode_wide(value), id, response_schema=self._decode_wide(schema)
                )
            case ["model", name, body]:
                return _MODELS[name].model_validate(self._decode_wide(body))
            case ["typed", kind, body]:
                return super().loads_typed((kind, body))
            case _:
                raise ValueError("Invalid Crew checkpoint value")


def _config(thread: str, namespace: str, id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread, "checkpoint_ns": namespace, "checkpoint_id": id}}


class SurrealCheckpointSaver(BaseCheckpointSaver[int]):
    """Store full graph snapshots and ordered idempotent task writes."""

    def __init__(self, db: AsyncSurrealConnection, write_lock: Lock) -> None:
        # Only application-owned models in Crew state may be revived from durable storage.
        serde = _CheckpointSerializer(allowed_msgpack_modules=None).with_msgpack_allowlist(
            tuple(_MODELS.values())
        )
        super().__init__(serde=serde)
        self._db = db
        self._write_lock = write_lock

    async def setup(self) -> None:
        async with self._write_lock:
            await self._db.query(
                f"DEFINE TABLE IF NOT EXISTS {_SNAPSHOT} SCHEMALESS;"
                f"DEFINE TABLE IF NOT EXISTS {_WRITES} SCHEMALESS;"
                f"DEFINE INDEX IF NOT EXISTS checkpoint_lookup ON {_SNAPSHOT}"
                " FIELDS thread_id, checkpoint_ns, checkpoint_id;"
                f"DEFINE INDEX IF NOT EXISTS checkpoint_write_lookup ON {_WRITES}"
                " FIELDS thread_id, checkpoint_ns, checkpoint_id;"
            )

    async def _read(self, query: str, **params: Any) -> Any:
        return await self._db.query(query, params).first()

    async def _checkpoint_tuple(self, row: dict[str, Any]) -> CheckpointTuple:
        thread, namespace, id = row["thread_id"], row["checkpoint_ns"], row["checkpoint_id"]
        writes = await self._read(
            f"SELECT task_path, task_id, write_index, channel, body FROM {_WRITES}"
            " WHERE thread_id = $thread AND checkpoint_ns = $namespace AND checkpoint_id = $id"
            " ORDER BY task_path, task_id, write_index",
            thread=thread,
            namespace=namespace,
            id=id,
        )
        parent = row.get("parent_id")
        return CheckpointTuple(
            config=_config(thread, namespace, id),
            checkpoint=self.serde.loads_typed(tuple(row["body"])),
            metadata=self.serde.loads_typed(tuple(row["metadata"])),
            parent_config=_config(thread, namespace, parent) if parent else None,
            pending_writes=[
                (write["task_id"], write["channel"], self.serde.loads_typed(tuple(write["body"])))
                for write in writes
            ],
        )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        scope = config["configurable"]
        thread, namespace = scope["thread_id"], scope.get("checkpoint_ns", "")
        if id := get_checkpoint_id(config):
            row = await self._read(
                "SELECT * FROM ONLY $record", record=RecordID(_SNAPSHOT, [thread, namespace, id])
            )
        else:
            rows = await self._read(
                f"SELECT * FROM {_SNAPSHOT} WHERE thread_id = $thread AND checkpoint_ns = $namespace"
                " ORDER BY checkpoint_id DESC LIMIT 1",
                thread=thread,
                namespace=namespace,
            )
            row = rows[0] if rows else None
        return None if row is None else await self._checkpoint_tuple(row)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if limit is not None and limit <= 0:
            return

        scope = config.get("configurable", {}) if config else {}
        conditions = []
        params = {}
        for key in ("thread_id", "checkpoint_ns", "checkpoint_id"):
            if key in scope:
                conditions.append(f"{key} = ${key}")
                params[key] = scope[key]
        if before and (before_id := get_checkpoint_id(before)):
            conditions.append("checkpoint_id < $before_id")
            params["before_id"] = before_id
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        bound = ""
        if limit is not None and not filter:
            bound = " LIMIT $limit"
            params["limit"] = limit
        rows = await self._read(
            f"SELECT * FROM {_SNAPSHOT}{where} ORDER BY checkpoint_id DESC{bound}", **params
        )
        for row in rows:
            if filter:
                metadata = self.serde.loads_typed(tuple(row["metadata"]))
                if any(metadata.get(key) != value for key, value in filter.items()):
                    continue
            yield await self._checkpoint_tuple(row)
            if limit is not None:
                limit -= 1
                if limit == 0:
                    break

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        scope = config["configurable"]
        thread = scope["thread_id"]
        namespace = scope.get("checkpoint_ns", "")
        id = checkpoint["id"]
        # The checkpoint contains complete channel values, so versions require no separate rows.
        row = {
            "thread_id": thread,
            "checkpoint_ns": namespace,
            "checkpoint_id": id,
            "parent_id": get_checkpoint_id(config),
            "body": list(self.serde.dumps_typed(checkpoint)),
            "metadata": list(self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))),
        }
        async with self._write_lock:
            await self._read(
                "UPSERT $record CONTENT $row RETURN NONE",
                record=RecordID(_SNAPSHOT, [thread, namespace, id]),
                row=row,
            )
        return _config(thread, namespace, id)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        scope = config["configurable"]
        thread = scope["thread_id"]
        namespace = scope.get("checkpoint_ns", "")
        id = scope["checkpoint_id"]
        regular = []
        special = []
        for index, (channel, value) in enumerate(writes):
            index = WRITES_IDX_MAP.get(channel, index)
            row = {
                "id": RecordID(_WRITES, [thread, namespace, id, task_id, index]),
                "thread_id": thread,
                "checkpoint_ns": namespace,
                "checkpoint_id": id,
                "task_id": task_id,
                "task_path": task_path,
                "write_index": index,
                "channel": channel,
                "body": list(self.serde.dumps_typed(value)),
            }
            (special if index < 0 else regular).append(row)
        if not regular and not special:
            return
        async with self._write_lock:
            await self._db.query(
                "BEGIN;"
                f"INSERT IGNORE INTO {_WRITES} $regular RETURN NONE;"
                f"INSERT INTO {_WRITES} $special ON DUPLICATE KEY UPDATE"
                " body = $input.body, task_path = $input.task_path RETURN NONE;"
                "COMMIT;",
                {"regular": regular, "special": special},
            )

    async def adelete_thread(self, thread_id: str) -> None:
        async with self._write_lock:
            await self._db.query(
                "BEGIN;"
                f"DELETE {_WRITES} WHERE thread_id = $thread;"
                f"DELETE {_SNAPSHOT} WHERE thread_id = $thread;"
                "COMMIT;",
                {"thread": thread_id},
            )
