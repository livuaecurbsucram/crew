"""Register and run two invoice actions in a separate service process."""

import argparse
import os
import time

import httpx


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


def run(base_url: str) -> None:
    headers = {}
    if token := os.getenv("CREW_REGISTRATION_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(base_url=base_url, timeout=180) as client:
        payload = {"actions": ACTIONS}
        if provider_token := os.getenv("CREW_INVOICE_PROVIDER_TOKEN"):
            payload["provider_token"] = provider_token
        registered = client.post("/api/v1/providers", headers=headers, json=payload)
        registered.raise_for_status()
        registration = registered.json()
        headers["Authorization"] = f"Bearer {registration['token']}"
        provider = f"/api/v1/providers/{registration['provider_id']}"
        print("Registered invoice_total and render_invoice", flush=True)

        while True:
            claim = client.post(f"{provider}/claim", headers=headers)
            claim.raise_for_status()
            invocation = claim.json()["invocation"]
            if invocation is None:
                time.sleep(0.15)
                continue
            try:
                result = {"output": HANDLERS[invocation["action"]](**invocation["input"])}
            except (KeyError, TypeError, ValueError) as exc:
                result = {"error": str(exc)}
            response = client.post(
                f"{provider}/invocations/{invocation['id']}/result", headers=headers, json=result
            )
            if response.status_code != 409:  # A cancelled invocation no longer accepts a result.
                response.raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Crew server origin")
    args = parser.parse_args()
    try:
        run(args.url)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
