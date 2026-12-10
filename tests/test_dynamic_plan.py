"""Exercise dynamic providers and the embedded vector catalog over HTTP."""

import asyncio
import json
import os
import random
from dataclasses import dataclass
from itertools import product

import httpx
import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp_tasks import call_tool_task
from mcp_types import LATEST_PROTOCOL_VERSION

DOMAINS = {
    "supplier": "supplier contact lists, vendor email addresses, and onboarding mailboxes",
    "purchases": "purchase order records, checkout carts, and retail order lines",
    "stock": "warehouse inventory, stock levels, and shelf counts",
    "receivables": "past-due invoices, outstanding receivables, and accounts aging balances",
    "reviews": "written customer feedback, product reviews, and customer ratings",
    "shipping": "dispatch manifests, outbound shipments, and package tracking records",
    "training": "employee training registrations and course enrollment records",
    "support": "help desk requests, service desk cases, and issue tickets",
}
OPERATIONS = {
    "normalize": "Canonicalize textual records by trimming whitespace and normalizing case",
    "deduplicate": "Remove duplicate values while keeping the first occurrence in input order",
    "aggregate": "Sum numeric amounts and aggregate a balance separately for each category or bucket",
    "count": "Return the number of items present and count the records in a list",
    "summarize": "Summarize key observations into a brief digest or descriptive overview",
    "sort": "Sort records in ascending deterministic order for easier comparison",
    "validate": "Check data quality and flag blank or missing entries",
    "redact": "Mask private characters so original values remain confidential",
}
ITEM_SCHEMAS = {
    "normalize": {"type": "string"},
    "summarize": {"type": "string"},
    "redact": {"type": "string"},
    "aggregate": {
        "type": "object",
        "properties": {"bucket": {"type": "string"}, "amount": {"type": "number"}},
        "required": ["bucket", "amount"],
    },
}
TARGET_QUERIES = {
    ("supplier", "normalize"): "standardize letter casing and whitespace in vendor email contacts",
    (
        "supplier",
        "deduplicate",
    ): "discard repeated supplier mailbox addresses, keeping the first copy",
    ("receivables", "aggregate"): "total unpaid invoice amounts for each receivables aging group",
    ("reviews", "count"): "how many customer review entries are in the product feedback list",
}
INPUTS = {
    "supplier_contacts": [" SAM@VENDOR.EXAMPLE ", "lee@vendor.example", "Sam@Vendor.Example"],
    "open_invoices": [
        {"bucket": "30 days", "amount": 120},
        {"bucket": "60 days", "amount": 40},
        {"bucket": "30 days", "amount": 15},
    ],
    "review_entries": ["Well made", "Arrived promptly", "Clear instructions"],
}
COMPLEX_PLAN = """Prepare three independent results for an operations report.
For supplier outreach, take the supplier_contacts input as array argument items
and trim whitespace and lowercase every vendor contact email address. Save that
output as cleaned_contacts. Use cleaned_contacts as items in the next action
to remove duplicated supplier mailbox addresses and keep their first-appearance
order. Save that result as unique_contacts.
For finance, take the open_invoices input as items and sum unpaid invoice
balance amounts separately per aging bucket. Save the result as aging_totals.
For merchandising, take the review_entries input as items and count the number
of product reviews in that customer feedback list. Save the result as review_count.
The supplier operations depend on each other and belong in one sequence. Each
of the finance and merchandising results is a separate independent tree. Keep
all input and output names exactly as written."""


@dataclass
class GeneratedCatalog:
    registrations: list[dict]
    names: dict[tuple[str, str], str]


def random_actions() -> GeneratedCatalog:
    rng = random.Random(126_079)
    tasks = list(product(DOMAINS, OPERATIONS))
    rng.shuffle(tasks)
    registrations = []
    names = {}
    for domain, operation in tasks:
        name = f"example_{rng.getrandbits(48):012x}"
        names[domain, operation] = name
        subject = DOMAINS[domain]
        operation_description = OPERATIONS[operation]
        description = rng.choice(
            [
                f"{operation_description} for {subject}.",
                f"Use on {subject}. {operation_description}.",
                f"Process {subject} with this operation. {operation_description}.",
            ]
        )
        registrations.append(
            {
                "name": name,
                "description": description,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "items": {"type": "array", "items": ITEM_SCHEMAS.get(operation, {})}
                    },
                    "required": ["items"],
                    "additionalProperties": False,
                },
            }
        )
    assert len(registrations) == len(set(names.values())) == 64
    assert len({action["description"] for action in registrations}) == 64
    return GeneratedCatalog(registrations, names)


async def register_actions(client: httpx.AsyncClient, catalog: GeneratedCatalog) -> dict:
    response = await client.post("/api/v1/providers", json={"actions": catalog.registrations})
    assert response.status_code == 201, response.text
    provider = response.json()
    assert set(provider["actions"]) == set(catalog.names.values())
    return provider


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
async def test_surreal_vectors_find_generated_external_actions_for_complex_plan(http_mcp_url):
    catalog = random_actions()
    async with httpx.AsyncClient(base_url=http_mcp_url.removesuffix("/mcp"), timeout=240) as api:
        await register_actions(api, catalog)

    async with Client(
        StreamableHttpTransport(http_mcp_url), mode=LATEST_PROTOCOL_VERSION, timeout=30
    ) as client:
        for target, query in TARGET_QUERIES.items():
            result = await client.call_tool("search", {"query": query, "limit": 6})
            matches = result.structured_content["result"]
            names = [match["name"] for match in matches]
            assert catalog.names[target] in names, (target, names)
            match = next(match for match in matches if match["name"] == catalog.names[target])
            assert match["description"] == next(
                entry["description"]
                for entry in catalog.registrations
                if entry["name"] == match["name"]
            )
            assert isinstance(match["score"], float)


def process_items(operation, items):
    def as_key(item):
        return json.dumps(item, sort_keys=True, separators=(",", ":"))

    match operation:
        case "normalize":
            return [item.strip().lower() for item in items]
        case "deduplicate":
            first = {}
            for item in items:
                first.setdefault(as_key(item), item)
            return list(first.values())
        case "aggregate":
            totals = {}
            for row in items:
                bucket = row["bucket"]
                totals[bucket] = totals.get(bucket, 0) + row["amount"]
            return totals
        case "count":
            return len(items)
        case "sort":
            return sorted(items, key=as_key)
        case "summarize":
            examples = ", ".join(items[:3])
            return (
                f"{len(items)} records. Sample entries are {examples}." if items else "0 records."
            )
        case "validate":
            missing = [
                index
                for index, item in enumerate(items)
                if item is None or (isinstance(item, str) and not item.strip())
            ]
            return {"valid": not missing, "missing_indices": missing}
        case "redact":
            return ["*" * len(item) for item in items]
        case _:
            pytest.fail(f"Unexpected operation {operation!r}")


@pytest.mark.parametrize(
    ("operation", "items", "expected"),
    [
        ("normalize", [" A ", "b"], ["a", "b"]),
        ("deduplicate", [{"b": 1, "a": 2}, {"a": 2, "b": 1}, 3], [{"b": 1, "a": 2}, 3]),
        ("aggregate", [{"bucket": "a", "amount": 5}, {"bucket": "a", "amount": 8}], {"a": 13}),
        ("count", ["a", "b"], 2),
        ("sort", ["b", "a"], ["a", "b"]),
        ("summarize", ["a", "b"], "2 records. Sample entries are a, b."),
        ("validate", [0, None, "   "], {"valid": False, "missing_indices": [1, 2]}),
        ("redact", ["ab", "c"], ["**", "*"]),
    ],
)
def test_generated_catalog_handlers_cover_all_operations(operation, items, expected):
    assert process_items(operation, items) == expected


async def provide_results(api, provider, operations, expected_names):
    headers = {"Authorization": f"Bearer {provider['token']}"}
    path = f"/api/v1/providers/{provider['provider_id']}"
    processed = []
    while len(processed) < len(expected_names):
        reply = await api.post(f"{path}/claim", headers=headers)
        assert reply.status_code == 200, reply.text
        invocation = reply.json()["invocation"]
        if invocation is None:
            await asyncio.sleep(0.05)
            continue
        name = invocation["action"]
        assert name in operations and name not in processed
        value = process_items(operations[name], invocation["input"]["items"])
        acknowledgment = await api.post(
            f"{path}/invocations/{invocation['id']}/result",
            json={"output": value},
            headers=headers,
        )
        assert acknowledgment.status_code == 204, acknowledgment.text
        processed.append(name)
    assert set(processed) == expected_names


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
async def test_live_formulate_and_execute_complex_plan_through_external_provider(http_mcp_url):
    catalog = random_actions()
    operations = {name: operation for (_, operation), name in catalog.names.items()}
    expected_names = {catalog.names[target] for target in TARGET_QUERIES}
    async with (
        httpx.AsyncClient(base_url=http_mcp_url.removesuffix("/mcp"), timeout=240) as api,
        Client(
            StreamableHttpTransport(http_mcp_url), mode=LATEST_PROTOCOL_VERSION, timeout=300
        ) as mcp,
    ):
        provider = await register_actions(api, catalog)
        result = await mcp.call_tool("formulate", {"plan": COMPLEX_PLAN, "inputs": INPUTS})
        plan = result.structured_content
        assert plan["status"] == "ready", plan
        assert plan["inputs"] == INPUTS
        assert len(plan["trees"]) == len(plan["reviews"]) == 3
        assert all(review["matches"] for review in plan["reviews"])
        matches = {
            action["name"]
            for assignment in plan["matches"]
            for intent in assignment["intents"]
            for action in intent["actions"]
        }
        assert expected_names <= matches
        idle = await api.post(
            f"/api/v1/providers/{provider['provider_id']}/claim",
            headers={"Authorization": f"Bearer {provider['token']}"},
        )
        assert idle.status_code == 200 and idle.json() == {"invocation": None}

        tasks = [
            await call_tool_task(mcp, "execute", {"tree": entry["tree"], "inputs": plan["inputs"]})
            for entry in plan["trees"]
        ]
        assert len({task.task_id for task in tasks}) == 3
        async with asyncio.timeout(30), asyncio.TaskGroup() as workers:
            workers.create_task(provide_results(api, provider, operations, expected_names))
            results = [workers.create_task(task.result()) for task in tasks]

    outputs = {}
    for task in results:
        result = task.result().structured_content
        assert result["status"] == "success", result
        outputs.update(result["outputs"])
    assert outputs == {
        "cleaned_contacts": ["sam@vendor.example", "lee@vendor.example", "sam@vendor.example"],
        "unique_contacts": ["sam@vendor.example", "lee@vendor.example"],
        "aging_totals": {"30 days": 135, "60 days": 40},
        "review_count": 3,
    }
