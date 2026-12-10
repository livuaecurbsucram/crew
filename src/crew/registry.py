"""Registration, validation, and discovery of leaf handlers."""

import inspect
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.exceptions import ValidationError as SchemaValidationError
from pydantic import BaseModel, JsonValue, ValidationError
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

type LeafKind = Literal["action", "condition"]


def external_schema_validator(
    schema: dict[str, Any], *, require_object: bool = False
) -> Draft202012Validator:
    """Validate a provider schema and allow only document-local references."""

    def check_refs(resource: Resource, resolver) -> None:
        value = resource.contents
        if not isinstance(value, dict):
            return
        dialect = value.get("$schema", "https://json-schema.org/draft/2020-12/schema")
        if dialect.rstrip("#") != "https://json-schema.org/draft/2020-12/schema":
            raise ValueError("External action schemas use JSON Schema draft 2020-12")
        for key in ("$ref", "$dynamicRef"):
            if reference := value.get(key):
                if not reference.startswith("#"):
                    raise ValueError(
                        "External action schemas only support local JSON Schema references"
                    )
                try:
                    resolver.lookup(reference)
                except Unresolvable as exc:
                    raise ValueError(f"Unresolvable JSON Schema reference: {reference}") from exc
        for child in resource.subresources():
            check_refs(child, resolver.in_subresource(child))

    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid JSON Schema: {exc.message}") from exc
    registry = Registry()
    root = DRAFT202012.create_resource(schema)
    check_refs(root, registry.resolver_with_root(root))
    if require_object and (kind := schema.get("type")) is not None:
        if kind != "object" and not (isinstance(kind, list) and "object" in kind):
            raise ValueError("External action input schema must allow an object")
    return Draft202012Validator(deepcopy(schema), registry=registry)


@dataclass(frozen=True)
class RegisteredAction:
    name: str
    description: str
    kind: LeafKind
    parameters: type[BaseModel] | Draft202012Validator
    handler: Callable[[Any], Awaitable[JsonValue]]
    output_schema: Draft202012Validator | None = None
    false_is_failure: bool = True

    @property
    def is_external(self) -> bool:
        return isinstance(self.parameters, Draft202012Validator)

    def describe(self) -> dict[str, Any]:
        parameters = self.parameters
        arguments = (
            deepcopy(parameters.schema)
            if isinstance(parameters, Draft202012Validator)
            else parameters.model_json_schema()
        )
        result = {
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "arguments": arguments,
        }
        if self.output_schema is not None:
            result["output_schema"] = deepcopy(self.output_schema.schema)
        return result

    def parse_args(self, args: dict[str, JsonValue]) -> BaseModel | dict[str, JsonValue]:
        if isinstance(self.parameters, Draft202012Validator):
            self._validate_schema(self.parameters, args)
            return args
        # Force rejection of extra arguments even when a plugin's model would ignore them.
        return self.parameters.model_validate(args, strict=True, extra="forbid")

    def preflight_args(self, args: dict[str, JsonValue], deferred: set[str]) -> None:
        if not deferred:
            self.parse_args(args)
            return
        if isinstance(self.parameters, Draft202012Validator):
            independent_constraints = {
                "required",
                "additionalProperties",
                "minProperties",
                "maxProperties",
                "propertyNames",
            }
            try:
                for error in self.parameters.iter_errors(args):
                    schema_path = list(error.schema_path)
                    is_independent = schema_path and schema_path[0] in {
                        "properties",
                        "patternProperties",
                        "additionalProperties",
                        "propertyNames",
                    }
                    if error.path and error.path[0] not in deferred and is_independent:
                        raise ValueError(error.message)
                    if (
                        not error.path
                        and schema_path == [error.validator]
                        and error.validator in independent_constraints
                    ):
                        raise ValueError(error.message)
            except Unresolvable as exc:
                raise ValueError(f"Unresolvable JSON Schema reference: {exc}") from exc
        else:
            try:
                self.parse_args(args)
            except ValidationError as exc:
                for error in exc.errors(include_url=False):
                    if error["loc"] and error["loc"][0] not in deferred:
                        raise ValueError(f"{error['loc'][0]}: {error['msg']}") from exc

    def validate_output(self, output: JsonValue) -> None:
        if self.output_schema is not None:
            self._validate_schema(self.output_schema, output)

    @staticmethod
    def _validate_schema(schema: Draft202012Validator, value: JsonValue) -> None:
        try:
            schema.validate(value)
        except SchemaValidationError as exc:
            raise ValueError(f"JSON Schema validation failed: {exc.message}") from exc
        except Unresolvable as exc:
            raise ValueError(f"Unresolvable JSON Schema reference: {exc}") from exc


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
        false_is_failure: bool = True,
    ) -> None:
        self._check_registration(name, description, handler)
        if kind not in ("action", "condition"):
            raise ValueError(f"Invalid leaf kind {kind!r}")
        self._entries[name] = RegisteredAction(
            name,
            description,
            kind,
            parameters,
            handler,
            false_is_failure=kind == "condition" or false_is_failure,
        )

    def register_external(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[[dict[str, JsonValue]], Awaitable[JsonValue]],
        *,
        output_schema: dict[str, Any] | None = None,
    ) -> None:
        self._check_registration(name, description, handler)
        self._entries[name] = RegisteredAction(
            name,
            description,
            "action",
            external_schema_validator(input_schema, require_object=True),
            handler,
            external_schema_validator(output_schema) if output_schema is not None else None,
        )

    def copy(self) -> ActionRegistry:
        return self.subset(self._entries)

    def subset(self, names: Iterable[str]) -> ActionRegistry:
        registry = ActionRegistry()
        registry._entries = {name: self._entries[name] for name in names if name in self._entries}
        return registry

    def _check_registration(
        self, name: str, description: str, handler: Callable[..., Awaitable[JsonValue]]
    ) -> None:
        if not name.strip() or not description.strip():
            raise ValueError("Registration requires a name and description")
        if name in self._entries:
            raise ValueError(f"Leaf {name!r} is already registered")
        if not inspect.iscoroutinefunction(handler):
            raise TypeError(f"Handler for {name!r} must be an async function")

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
