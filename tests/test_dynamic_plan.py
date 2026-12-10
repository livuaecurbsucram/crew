"""Replay typed chat requests against real planning and WebSocket action execution."""

import asyncio
import json
import os
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import dataclass
from datetime import date

import pytest
from action_catalog import make_catalog
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp_tasks import call_tool_task
from mcp_types import LATEST_PROTOCOL_VERSION

from crew.provider import Invocation, ProviderClient


def record_schema(**fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def list_schema(items):
    return {"type": "array", "items": items}


STRING = {"type": "string"}
NUMBER = {"type": "number"}
INTEGER = {"type": "integer", "minimum": 0}
TEXT_LIST = list_schema(STRING)
NUMBER_MAP = {"type": "object", "additionalProperties": NUMBER}
STOCK_ROWS = list_schema(record_schema(sku=STRING, bin=STRING, quantity=INTEGER))
ENROLLMENTS = list_schema(
    record_schema(learner_id=STRING, due_date=STRING, completed={"type": "boolean"})
)
INVOICES = list_schema(record_schema(bucket=STRING, amount=NUMBER))
DELIVERIES = list_schema(record_schema(carrier=STRING, delay_minutes=NUMBER))

ACTION_SCHEMAS = {
    "supplier_email_normalize": (record_schema(items=TEXT_LIST), TEXT_LIST),
    "supplier_email_deduplicate": (record_schema(items=TEXT_LIST), TEXT_LIST),
    "receivable_aging_totals": (record_schema(items=INVOICES), NUMBER_MAP),
    "review_count": (record_schema(items=TEXT_LIST), INTEGER),
    "inventory_consolidate": (record_schema(rows=STOCK_ROWS), STOCK_ROWS),
    "inventory_reorder_flags": (
        record_schema(rows=STOCK_ROWS, floors={"type": "object", "additionalProperties": INTEGER}),
        TEXT_LIST,
    ),
    "shipment_carrier_delay": (record_schema(deliveries=DELIVERIES), NUMBER_MAP),
    "training_overdue_ids": (record_schema(enrollments=ENROLLMENTS, as_of=STRING), TEXT_LIST),
}


def normalize_emails(items):
    return [item.strip().lower() for item in items]


def deduplicate_emails(items):
    return list(dict.fromkeys(items))


def total_by_age(items):
    totals = defaultdict(int)
    for invoice in items:
        totals[invoice["bucket"]] += invoice["amount"]
    return dict(totals)


def count_reviews(items):
    return len(items)


def consolidate_stock(rows):
    balances = defaultdict(int)
    for row in rows:
        balances[row["sku"], row["bin"]] += row["quantity"]
    return [
        {"sku": sku, "bin": bin_name, "quantity": quantity}
        for (sku, bin_name), quantity in balances.items()
    ]


def reorder_flags(rows, floors):
    quantities = defaultdict(int)
    for row in rows:
        quantities[row["sku"]] += row["quantity"]
    return [sku for sku, floor in floors.items() if quantities[sku] < floor]


def mean_carrier_delay(deliveries):
    delays = defaultdict(list)
    for delivery in deliveries:
        delays[delivery["carrier"]].append(delivery["delay_minutes"])
    return {carrier: sum(values) / len(values) for carrier, values in delays.items()}


def overdue_enrollments(enrollments, as_of):
    deadline = date.fromisoformat(as_of)
    return [
        enrollment["learner_id"]
        for enrollment in enrollments
        if not enrollment["completed"] and date.fromisoformat(enrollment["due_date"]) < deadline
    ]


HANDLERS = {
    "supplier_email_normalize": normalize_emails,
    "supplier_email_deduplicate": deduplicate_emails,
    "receivable_aging_totals": total_by_age,
    "review_count": count_reviews,
    "inventory_consolidate": consolidate_stock,
    "inventory_reorder_flags": reorder_flags,
    "shipment_carrier_delay": mean_carrier_delay,
    "training_overdue_ids": overdue_enrollments,
}


@dataclass(frozen=True)
class ChatCase:
    message: str
    inputs: dict
    assignments: tuple[tuple[str, ...], ...]
    expected_outputs: dict
    expected_inputs: dict


SUPPLIER_REPORT = ChatCase(
    message="""I'm pulling together Monday's supplier, finance, and merchandising update.
Could you clean the vendor email list in supplier_contacts? Strip the surrounding
whitespace and make every address lowercase. Keep that list as cleaned_contacts,
then use the cleaned list to remove duplicate mailbox addresses, keeping each
address where it first appeared. Call that unique_contacts.

Separately, Finance needs the total unpaid amount in each aging bucket from
open_invoices, labeled aging_totals. Merchandising wants a simple count of the
written product reviews in review_entries, labeled review_count. The supplier,
finance, and merchandising results can be prepared independently. Please bring
all four named results back together in the update.""",
    inputs={
        "supplier_contacts": [" SAM@VENDOR.EXAMPLE ", "lee@vendor.example", "Sam@Vendor.Example"],
        "open_invoices": [
            {"bucket": "30 days", "amount": 120},
            {"bucket": "60 days", "amount": 40},
            {"bucket": "30 days", "amount": 15},
        ],
        "review_entries": ["Well made", "Arrived promptly", "Clear instructions"],
    },
    assignments=(
        ("supplier_email_normalize", "supplier_email_deduplicate"),
        ("receivable_aging_totals",),
        ("review_count",),
    ),
    expected_outputs={
        "cleaned_contacts": ["sam@vendor.example", "lee@vendor.example", "sam@vendor.example"],
        "unique_contacts": ["sam@vendor.example", "lee@vendor.example"],
        "aging_totals": {"30 days": 135, "60 days": 40},
        "review_count": 3,
    },
    expected_inputs={
        "supplier_email_normalize": {
            "items": [" SAM@VENDOR.EXAMPLE ", "lee@vendor.example", "Sam@Vendor.Example"]
        },
        "supplier_email_deduplicate": {
            "items": ["sam@vendor.example", "lee@vendor.example", "sam@vendor.example"]
        },
        "receivable_aging_totals": {
            "items": [
                {"bucket": "30 days", "amount": 120},
                {"bucket": "60 days", "amount": 40},
                {"bucket": "30 days", "amount": 15},
            ]
        },
        "review_count": {"items": ["Well made", "Arrived promptly", "Clear instructions"]},
    },
)

WAREHOUSE_ROWS = [
    {"sku": "A19", "bin": "N1", "quantity": 2},
    {"sku": "B07", "bin": "S2", "quantity": 8},
    {"sku": "A19", "bin": "N1", "quantity": 1},
    {"sku": "A19", "bin": "S2", "quantity": 4},
    {"sku": "C50", "bin": "S2", "quantity": 3},
]
CONSOLIDATED_ROWS = [
    {"sku": "A19", "bin": "N1", "quantity": 3},
    {"sku": "B07", "bin": "S2", "quantity": 8},
    {"sku": "A19", "bin": "S2", "quantity": 4},
    {"sku": "C50", "bin": "S2", "quantity": 3},
]
FLOORS = {"A19": 8, "B07": 8, "C50": 4}
DELIVERY_EVENTS = [
    {"carrier": "North Freight", "delay_minutes": 26},
    {"carrier": "West Parcel", "delay_minutes": 6},
    {"carrier": "North Freight", "delay_minutes": 14},
    {"carrier": "West Parcel", "delay_minutes": -2},
]
ENROLLMENT_ROWS = [
    {"learner_id": "T-120", "due_date": "2026-12-09", "completed": False},
    {"learner_id": "T-021", "due_date": "2026-12-05", "completed": True},
    {"learner_id": "T-808", "due_date": "2026-12-10", "completed": False},
    {"learner_id": "T-446", "due_date": "2026-12-06", "completed": False},
    {"learner_id": "T-407", "due_date": "2026-12-15", "completed": False},
]
WAREHOUSE_BRIEF = ChatCase(
    message="""Can you get the distribution center's handoff ready for our morning call?
The cycle count in warehouse_rows has multiple quantity entries for some SKU and
bin combinations. Roll those entries up into one total quantity per SKU and bin
and call the reconciled list stock_by_bin. Then use that reconciled list to work
out which SKUs are below the reorder floor in reorder_floors. Compare each SKU's
total across all of its bins with that SKU's floor, and give me just the SKU IDs
that are strictly below it, labeled reorder_skus.

While that's underway, I need the average delivery delay in minutes for each
carrier in delivery_events. Use the signed minute values as given and label
this average_delay_by_carrier. For the training handoff, find the learner IDs in
training_rows whose training enrollment was incomplete and whose due date was
before Dec 10, 2026. Keep the order from training_rows and call the list
overdue_learner_ids. The inventory, carrier and training parts are independent.
Please return the three parts together.""",
    inputs={
        "warehouse_rows": WAREHOUSE_ROWS,
        "reorder_floors": FLOORS,
        "delivery_events": DELIVERY_EVENTS,
        "training_rows": ENROLLMENT_ROWS,
    },
    assignments=(
        ("inventory_consolidate", "inventory_reorder_flags"),
        ("shipment_carrier_delay",),
        ("training_overdue_ids",),
    ),
    expected_outputs={
        "stock_by_bin": CONSOLIDATED_ROWS,
        "reorder_skus": ["A19", "C50"],
        "average_delay_by_carrier": {"North Freight": 20.0, "West Parcel": 2.0},
        "overdue_learner_ids": ["T-120", "T-446"],
    },
    expected_inputs={
        "inventory_consolidate": {"rows": WAREHOUSE_ROWS},
        "inventory_reorder_flags": {"rows": CONSOLIDATED_ROWS, "floors": FLOORS},
        "shipment_carrier_delay": {"deliveries": DELIVERY_EVENTS},
        "training_overdue_ids": {"enrollments": ENROLLMENT_ROWS, "as_of": "2026-12-10"},
    },
)


@pytest.mark.parametrize(
    "scenario", (SUPPLIER_REPORT, WAREHOUSE_BRIEF), ids=("suppliers", "warehouse")
)
def test_chat_scenario_handlers_produce_expected_operations(scenario):
    output_names = tuple(scenario.expected_outputs)
    assert set(HANDLERS) == set(ACTION_SCHEMAS)
    for operation, output in zip(scenario.expected_inputs, output_names, strict=True):
        assert (
            HANDLERS[operation](**scenario.expected_inputs[operation])
            == scenario.expected_outputs[output]
        )


def leaves(tree):
    if "children" in tree:
        return tuple(name for child in tree["children"] for name in leaves(child))
    if "child" in tree:
        return leaves(tree["child"])
    return (tree["name"],)


def format_reply(outputs):
    rows = (
        f"| {name.replace('_', ' ').capitalize()} | {json.dumps(value, ensure_ascii=False)} |"
        for name, value in outputs.items()
    )
    return "\n".join(
        ("Your operations update is ready.", "", "| Result | Value |", "| --- | --- |", *rows)
    )


async def run_chat_turn(mcp, scenario, catalog, received):
    form = await mcp.call_tool("formulate", {"plan": scenario.message, "inputs": scenario.inputs})
    proposal = form.structured_content
    assert proposal["status"] == "ready", proposal
    assert proposal["inputs"] == scenario.inputs
    assert len(proposal["trees"]) == len(proposal["reviews"]) == len(scenario.assignments)
    assert all(review["matches"] for review in proposal["reviews"])
    assert received == [], "Formulation must return the proposal before dispatching any action"

    expected_branches = {
        tuple(catalog.names[key] for key in operations) for operations in scenario.assignments
    }
    observed_branches = set()
    for candidate, match in zip(proposal["trees"], proposal["matches"], strict=True):
        tree = candidate["tree"]
        branch = leaves(tree)
        if len(branch) > 1:
            assert tree["type"] == "sequence", tree
        observed_branches.add(branch)
        assert candidate["objective"] == match["objective"]
        retrieved = {action["name"] for intent in match["intents"] for action in intent["actions"]}
        assert set(branch) <= retrieved
    assert observed_branches == expected_branches

    async with asyncio.timeout(45):
        tasks = await asyncio.gather(
            *(
                call_tool_task(
                    mcp, "execute", {"tree": candidate["tree"], "inputs": proposal["inputs"]}
                )
                for candidate in proposal["trees"]
            )
        )
        assert len({task.task_id for task in tasks}) == len(scenario.assignments)
        results = await asyncio.gather(*(task.result() for task in tasks))

    outputs = {}
    for tool_response in results:
        result = tool_response.structured_content
        assert result["status"] == "success", result
        assert not (outputs.keys() & result["outputs"].keys())
        outputs.update(result["outputs"])

    assert outputs == scenario.expected_outputs
    expected_invocations = {
        catalog.names[key]: arguments for key, arguments in scenario.expected_inputs.items()
    }
    assert Counter(job.action for job in received) == Counter(expected_invocations.keys())
    assert {job.action: job.input for job in received} == expected_invocations
    ordered_actions = [job.action for job in received]
    for chain in expected_branches:
        indices = [ordered_actions.index(name) for name in chain]
        assert indices == sorted(indices)
    return format_reply(outputs)


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
async def test_live_chat_plans_return_combined_results_via_websocket_provider(http_mcp_url):
    catalog = make_catalog(
        overrides={
            key: {"input_schema": schema[0], "output_schema": schema[1]}
            for key, schema in ACTION_SCHEMAS.items()
        }
    )
    handlers = {catalog.names[key]: handler for key, handler in HANDLERS.items()}
    received = []

    async def invoke(job: Invocation):
        received.append(job)
        return handlers[job.action](**job.input)

    async with (
        ProviderClient(http_mcp_url.removesuffix("/mcp"), catalog.registrations) as provider,
        Client(
            StreamableHttpTransport(http_mcp_url), mode=LATEST_PROTOCOL_VERSION, timeout=300
        ) as mcp,
    ):
        assert len(provider.registration["actions"]) == 256
        assert set(provider.registration["actions"]) == set(catalog.names.values())
        serve_task = asyncio.create_task(provider.serve(invoke))
        try:
            for scenario in (SUPPLIER_REPORT, WAREHOUSE_BRIEF):
                reply = await run_chat_turn(mcp, scenario, catalog, received)
                assert reply.startswith("Your operations update is ready.")
                for output_name, value in scenario.expected_outputs.items():
                    label = output_name.replace("_", " ").capitalize()
                    assert f"| {label} | {json.dumps(value, ensure_ascii=False)} |" in reply
                received.clear()
        finally:
            serve_task.cancel()
            with suppress(asyncio.CancelledError):
                await serve_task
