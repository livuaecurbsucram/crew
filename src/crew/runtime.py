"""Connect registered actions, the embedded database, and live invocations."""

import asyncio
import re
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from openai import APIError
from pydantic import JsonValue

from crew.registry import ActionRegistry
from crew.saved_trees import bind_saved_trees
from crew.storage import Storage


def _names_action(query: str, name: str) -> bool:
    # Exact names identify a local action. An underscored name can also occur in a phrase.
    query, name = query.strip().casefold(), name.casefold()
    return query == name or (
        "_" in name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", query) is not None
    )


class ProviderDeliveryConflict(RuntimeError):
    """The invocation belongs to another provider connection."""


@dataclass
class ProviderConnection:
    available: asyncio.Event = field(default_factory=asyncio.Event)
    running: set[str] = field(default_factory=set)
    cancellations: deque[str] = field(default_factory=deque)
    closed: bool = False

    def stop(self) -> None:
        self.closed = True
        self.available.set()


class CrewRuntime:
    def __init__(
        self, builtins: ActionRegistry, storage: Storage, *, invocation_timeout: float = 60
    ) -> None:
        self.builtins = builtins
        self.storage = storage
        self.invocation_timeout = invocation_timeout
        self._finished: dict[str, asyncio.Event] = {}
        self._connections: dict[str, ProviderConnection] = {}
        self._delivery_lock = asyncio.Lock()

    async def registry(self) -> ActionRegistry:
        registry = self.builtins.copy()
        saved = await self.storage.saved_trees()
        for action in await self.storage.actions():
            registry.register_external(
                action["name"],
                action["description"],
                action["input_schema"],
                self._handler(action["provider_id"], action["name"]),
                output_schema=action.get("output_schema"),
            )
        bind_saved_trees(registry, saved)
        return registry

    async def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        local = self.builtins.search(query, limit=max(limit, len(self.builtins.catalog())))
        by_name = {entry["name"] for entry in local if _names_action(query, entry["name"])}
        try:
            external, local_scores = await self.storage.search_with_local(
                query,
                limit=limit,
                descriptions=(
                    entry["description"] for entry in local if entry["name"] not in by_name
                ),
            )
        except APIError:
            if local:
                return local[:limit]
            raise
        if not external:
            return local[:limit]

        # Compare cosine scores across sources. Use lexical rank only to break local ties.
        ranked = []
        for entry in local:
            name = entry["name"]
            if name in by_name:
                ranked.append(((-1.0, 0, -entry["score"], name), {**entry, "score": 1.0}))
            elif (score := local_scores.get(entry["description"])) is not None:
                ranked.append(((-score, 2, -entry["score"], name), {**entry, "score": score}))
        for entry in external:
            result = {
                "name": entry["name"],
                "description": entry["description"],
                "kind": "action",
                "arguments": entry["input_schema"],
                "output_schema": entry.get("output_schema"),
                "score": entry["score"],
            }
            ranked.append(((-result["score"], 1, 0.0, result["name"]), result))
        ranked.sort(key=lambda item: item[0])
        return [entry for _, entry in ranked[:limit]]

    def _handler(
        self, provider: str, action: str
    ) -> Callable[[dict[str, JsonValue]], Awaitable[JsonValue]]:
        async def invoke(inputs: dict[str, JsonValue]) -> JsonValue:
            return await self.invoke(provider, action, inputs)

        return invoke

    async def invoke(self, provider: str, action: str, inputs: dict[str, JsonValue]) -> JsonValue:
        invocation_id = uuid4().hex
        finished = asyncio.Event()
        self._finished[invocation_id] = finished
        terminal = False
        try:
            await self.storage.enqueue(provider, action, inputs, invocation_id=invocation_id)
            if connection := self._connections.get(provider):
                connection.available.set()
            async with asyncio.timeout(self.invocation_timeout):
                await finished.wait()
            result = await self.storage.invocation(provider, invocation_id)
            if result is None:
                raise RuntimeError("Action invocation was lost")
            terminal = True
            if result["status"] != "completed":
                raise RuntimeError(
                    result.get("error", f"Invocation ended with status {result['status']}")
                )
            return result["output"]
        except TimeoutError:
            raise TimeoutError(f"External action {action!r} did not return in time") from None
        finally:
            self._finished.pop(invocation_id, None)
            if not terminal:
                await self._cancel(provider, invocation_id)

    async def _cancel(self, provider: str, invocation_id: str) -> None:
        async with self._delivery_lock:
            await self.storage.cancel(provider, invocation_id)
            connection = self._connections.get(provider)
            if connection is not None and invocation_id in connection.running:
                connection.running.remove(invocation_id)
                if not connection.closed:
                    connection.cancellations.append(invocation_id)
                    connection.available.set()

    @asynccontextmanager
    async def connect_provider(self, provider: str) -> AsyncIterator[ProviderConnection]:
        connection = ProviderConnection()
        async with self._delivery_lock:
            if provider in self._connections:
                raise ProviderDeliveryConflict("Provider already has an active WebSocket")
            self._connections[provider] = connection
            connection.available.set()

        try:
            yield connection
        finally:
            connection.stop()
            async with self._delivery_lock:
                del self._connections[provider]
                for invocation_id in connection.running:
                    await self._complete(
                        provider, invocation_id, {"error": "External provider disconnected"}
                    )

    async def claim_http(self, provider: str) -> dict[str, Any] | None:
        async with self._delivery_lock:
            if provider in self._connections:
                raise ProviderDeliveryConflict("Provider already has an active WebSocket")
            return await self.storage.claim(provider)

    async def next_provider_message(
        self, provider: str, connection: ProviderConnection
    ) -> dict[str, Any] | None:
        async with self._delivery_lock:
            if connection.closed:
                return None
            if connection.cancellations:
                return {"type": "cancel", "id": connection.cancellations.popleft()}
            invocation = await self.storage.claim(provider)
            if invocation is None:
                return None
            connection.running.add(invocation["id"])
            return {"type": "invoke", **invocation}

    async def publish(
        self,
        provider: str,
        invocation_id: str,
        result: dict,
        *,
        connection: ProviderConnection | None = None,
    ) -> bool:
        async with self._delivery_lock:
            active = self._connections.get(provider)
            claim = active if active is not None and invocation_id in active.running else None
            if claim is not connection:
                raise ProviderDeliveryConflict("Invocation was not delivered on this connection")
            finished = await self._complete(provider, invocation_id, result)
            if finished and connection is not None:
                connection.running.remove(invocation_id)
            return finished

    async def _complete(self, provider: str, invocation_id: str, result: dict) -> bool:
        completed = await self.storage.complete(provider, invocation_id, result)
        if (event := self._finished.get(invocation_id)) is not None:
            if completed:
                event.set()
            else:
                # A cancelled socket task can leave a committed result before notifying its waiter.
                record = await self.storage.invocation(provider, invocation_id)
                if record is not None and record["status"] in {"completed", "failed"}:
                    event.set()
        return completed
