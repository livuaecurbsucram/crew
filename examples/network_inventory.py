"""Register a read-only inventory of this host's network interfaces and assigned IPs."""

import argparse
import asyncio
import os
import socket

import psutil

from crew.provider import Invocation, ProviderClient


def list_local_interfaces() -> list[str]:
    """Return names for interfaces with or without assigned IP addresses."""
    return sorted(psutil.net_if_stats().keys() | psutil.net_if_addrs().keys())


def list_local_ip_addresses() -> list[dict[str, str]]:
    """Return assigned IPv4 and IPv6 addresses with their interface names."""
    families = {socket.AF_INET: "IPv4", socket.AF_INET6: "IPv6"}
    rows = {
        (interface, families[entry.family], entry.address)
        for interface, entries in psutil.net_if_addrs().items()
        for entry in entries
        if entry.family in families and entry.address
    }
    return [
        {"interface": interface, "family": family, "address": address}
        for interface, family, address in sorted(rows)
    ]


NO_ARGUMENTS = {"type": "object", "additionalProperties": False}
ACTIONS = [
    {
        "name": "list_local_interfaces",
        "description": "List this host's local network interface names, including inactive interfaces.",
        "input_schema": NO_ARGUMENTS,
        "output_schema": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "uniqueItems": True,
        },
    },
    {
        "name": "list_local_ip_addresses",
        "description": "List assigned IPv4 and IPv6 addresses on this host with their local interface names.",
        "input_schema": NO_ARGUMENTS,
        "output_schema": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "interface": {"type": "string", "minLength": 1},
                    "family": {"enum": ["IPv4", "IPv6"]},
                    "address": {"type": "string", "minLength": 1},
                },
                "required": ["interface", "family", "address"],
                "additionalProperties": False,
            },
            "uniqueItems": True,
        },
    },
]
HANDLERS = {
    "list_local_interfaces": list_local_interfaces,
    "list_local_ip_addresses": list_local_ip_addresses,
}


async def run(base_url: str) -> None:
    async def handle(job: Invocation) -> list[str] | list[dict[str, str]]:
        return await asyncio.to_thread(HANDLERS[job.action])

    async with ProviderClient(
        base_url,
        ACTIONS,
        provider_token=os.getenv("CREW_NETWORK_INVENTORY_PROVIDER_TOKEN"),
        registration_token=os.getenv("CREW_REGISTRATION_TOKEN"),
    ) as provider:
        print("Registered list_local_interfaces and list_local_ip_addresses", flush=True)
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
