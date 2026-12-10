"""Register and run two invoice actions in a separate service process."""

import argparse
import asyncio
import os

from crew.provider import Invocation, ProviderClient


def invoice_total(quantity: int, unit_cents: int) -> int:
    return quantity * unit_cents


def render_invoice(reference: str, total_cents: int) -> str:
    dollars, cents = divmod(total_cents, 100)
    return f"Invoice {reference}: USD {dollars}.{cents:02d}"


def object_schema(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


ACTIONS = [
    {
        "name": "invoice_total",
        "description": "Calculate the total invoice amount in cents from a quantity and unit price.",
        "input_schema": object_schema(
            {
                "quantity": {"type": "integer", "minimum": 0},
                "unit_cents": {"type": "integer", "minimum": 0},
            }
        ),
        "output_schema": {"type": "integer", "minimum": 0},
    },
    {
        "name": "render_invoice",
        "description": "Format an invoice reference and a total in cents into a dollar amount.",
        "input_schema": object_schema(
            {
                "reference": {"type": "string"},
                "total_cents": {"type": "integer", "minimum": 0},
            }
        ),
        "output_schema": {"type": "string"},
    },
]
HANDLERS = {"invoice_total": invoice_total, "render_invoice": render_invoice}


async def run(base_url: str) -> None:
    async def handle(job: Invocation) -> str | int:
        return HANDLERS[job.action](**job.input)

    async with ProviderClient(
        base_url,
        ACTIONS,
        provider_token=os.getenv("CREW_INVOICE_PROVIDER_TOKEN"),
        registration_token=os.getenv("CREW_REGISTRATION_TOKEN"),
    ) as provider:
        print("Registered invoice_total and render_invoice", flush=True)
        await provider.serve(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Crew server origin")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.url))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
