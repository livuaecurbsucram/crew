"""Registration, validation, and discovery of leaf handlers."""

import inspect
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, JsonValue

type LeafKind = Literal["action", "condition"]


@dataclass(frozen=True)
class RegisteredAction:
    name: str
    description: str
    kind: LeafKind
    parameters: type[BaseModel]
    handler: Callable[[Any], Awaitable[JsonValue]]

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "arguments": self.parameters.model_json_schema(),
        }

    def parse_args(self, args: dict[str, JsonValue]) -> BaseModel:
        # Force rejection of extra arguments even when a plugin's model would ignore them.
        return self.parameters.model_validate(args, strict=True, extra="forbid")


def _words(text: str) -> Counter[str]:
    return Counter(re.findall(r"[^\W_]+", text.casefold()))


class ActionRegistry:
    """An explicit catalog of callable leaves and their argument contracts."""

    def __init__(self) -> None:
        self._entries: dict[str, RegisteredAction] = {}

    def register[Parameters: BaseModel](
        self,
        name: str,
        description: str,
        parameters: type[Parameters],
        handler: Callable[[Parameters], Awaitable[JsonValue]],
        *,
        kind: LeafKind = "action",
    ) -> None:
        if not name.strip() or not description.strip():
            raise ValueError("Registration requires a name and description")
        if name in self._entries:
            raise ValueError(f"Leaf {name!r} is already registered")
        if kind not in ("action", "condition"):
            raise ValueError(f"Invalid leaf kind {kind!r}")
        if not inspect.iscoroutinefunction(handler):
            raise TypeError(f"Handler for {name!r} must be an async function")
        self._entries[name] = RegisteredAction(name, description, kind, parameters, handler)

    def resolve(self, name: str, kind: LeafKind) -> RegisteredAction:
        entry = self._entries.get(name)
        if entry is None or entry.kind != kind:
            raise ValueError(f"No registered {kind} named {name!r}")
        return entry

    def catalog(self) -> list[dict[str, Any]]:
        return [self._entries[name].describe() for name in sorted(self._entries)]

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Rank matching names and descriptions using BM25 with a name boost."""
        terms = _words(query)
        if not terms:
            raise ValueError("Search query must include at least one word")
        if limit < 1:
            raise ValueError("Search limit must be positive")
        if not self._entries:
            return []

        documents = []
        frequencies: Counter[str] = Counter()
        for entry in self._entries.values():
            name = _words(entry.name)
            document = _words(entry.description) + name
            documents.append((entry, name, document))
            frequencies.update(document.keys())

        count = len(documents)
        average_length = sum(document.total() for _, _, document in documents) / count
        ranked = []
        for entry, name, document in documents:
            normalization = 1.2 * (0.25 + 0.75 * document.total() / average_length)
            score = 0.0
            for term in terms:
                matches = document[term]
                if matches:
                    idf = math.log1p((count - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
                    score += idf * (2.2 * matches / (matches + normalization) + bool(name[term]))
            if score:
                ranked.append((score, entry))

        ranked.sort(key=lambda hit: (-hit[0], hit[1].name))
        return [{**entry.describe(), "score": score} for score, entry in ranked[:limit]]
