"""Connect registered actions, the embedded database, and live invocations."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from openai import APIError
from pydantic import JsonValue

from crew.registry import ActionRegistry
from crew.storage import Storage


class CrewRuntime:
    def __init__(
        self, builtins: ActionRegistry, storage: Storage, *, invocation_timeout: float = 60
    ) -> None:
        self.builtins = builtins
        self.storage = storage
        self.invocation_timeout = invocation_timeout
        self._finished: dict[str, asyncio.Event] = {}

    async def registry(self) -> ActionRegistry:
        registry = self.builtins.copy()
        for action in await self.storage.actions():
            registry.register_external(
                action["name"],
                action["description"],
                action["input_schema"],
                self._handler(action["provider_id"], action["name"]),
                output_schema=action.get("output_schema"),
            )
        return registry

    async def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        local = self.builtins.search(query, limit=limit)
        try:
            external = await self.storage.search(query, limit=limit)
        except APIError:
            if local:
                return local
            raise
        if not external:
            return local

        return sorted(
            [
                *({**entry, "score": entry["score"] / (1 + entry["score"])} for entry in local),
                *(
                    {
                        "name": entry["name"],
                        "description": entry["description"],
                        "kind": "action",
                        "arguments": entry["input_schema"],
                        "output_schema": entry.get("output_schema"),
                        "score": entry["score"],
                    }
                    for entry in external
                ),
            ],
            key=lambda entry: (-entry["score"], entry["name"]),
        )[:limit]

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
                await self.storage.cancel(provider, invocation_id)

    async def publish(self, provider: str, invocation_id: str, result: dict) -> bool:
        completed = await self.storage.complete(provider, invocation_id, result)
        if completed and (event := self._finished.get(invocation_id)) is not None:
            event.set()
        return completed
