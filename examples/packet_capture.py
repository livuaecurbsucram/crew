"""Rank IP addresses in previously collected classic pcap files through Crew."""

import argparse
import asyncio
import ipaddress
import json
import struct
from collections import Counter
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp_tasks import call_tool_task

from crew.config import load_config

_PCAP_FORMATS = {
    b"\xd4\xc3\xb2\xa1": ("<", 1_000_000),
    b"\xa1\xb2\xc3\xd4": (">", 1_000_000),
    b"\x4d\x3c\xb2\xa1": ("<", 1_000_000_000),
    b"\xa1\xb2\x3c\x4d": (">", 1_000_000_000),
}
_SUPPORTED_LINK_TYPES = {0, 1, 101, 108, 113, 228, 229, 276}
_COLLECTION = "packet_captures"


def _read(source: BinaryIO, length: int) -> bytes:
    data = source.read(length)
    if len(data) != length:
        raise ValueError("Truncated pcap file")
    return data


def _ip_endpoints(frame: bytes, link_type: int) -> set[str]:
    protocol = None
    match link_type:
        case 1:  # Ethernet, including VLAN tags.
            offset = 14
            protocol = int.from_bytes(frame[12:14])
            while protocol in {0x8100, 0x88A8, 0x9100}:
                offset += 4
                protocol = int.from_bytes(frame[offset - 2 : offset])
        case 0 | 108:  # BSD null or loopback.
            offset = 4
        case 113:  # Linux cooked v1.
            offset = 16
            protocol = int.from_bytes(frame[14:16])
        case 276:  # Linux cooked v2.
            offset = 20
            protocol = int.from_bytes(frame[:2])
        case _:  # Raw IP link types.
            offset = 0
    if offset >= len(frame) or protocol not in {None, 0x0800, 0x86DD}:
        return set()

    packet = frame[offset:]
    match packet[0] >> 4:
        case 4 if len(packet) >= 20:
            addresses = (packet[12:16], packet[16:20])
        case 6 if len(packet) >= 40:
            addresses = (packet[8:24], packet[24:40])
        case _:
            return set()
    return {str(ipaddress.ip_address(address)) for address in addresses}


def summarize_pcap(
    source: BinaryIO, *, start: Decimal | None = None, end: Decimal | None = None
) -> dict:
    """Count packets and IP endpoints within the Unix-time window [start, end)."""
    if start is not None and end is not None and start >= end:
        raise ValueError("The capture window end must be later than its start")
    format_info = _PCAP_FORMATS.get(_read(source, 4))
    if format_info is None:
        raise ValueError("Expected a classic pcap file with a recognized byte order")
    order, time_units = format_info
    major, minor, _, _, snaplen, network = struct.unpack(f"{order}HHIIII", _read(source, 20))
    link_type = network & 0xFFFF
    if (major, minor) != (2, 4) or link_type not in _SUPPORTED_LINK_TYPES:
        raise ValueError(f"Unsupported pcap version {major}.{minor} or link type {link_type}")

    record_header = struct.Struct(f"{order}IIII")
    packet_count = 0
    endpoints: Counter[str] = Counter()
    while header := source.read(record_header.size):
        if len(header) != record_header.size:
            raise ValueError("Truncated pcap packet header")
        seconds, fraction, captured, original = record_header.unpack(header)
        if fraction >= time_units or captured > min(snaplen, original, 16 * 1024 * 1024):
            raise ValueError("Invalid pcap packet timestamp or length")
        frame = _read(source, captured)
        timestamp = seconds + Decimal(fraction) / time_units
        if (start is not None and timestamp < start) or (end is not None and timestamp >= end):
            continue
        packet_count += 1
        endpoints.update(_ip_endpoints(frame, link_type))

    return {
        "packets": packet_count,
        "addresses": [
            {"address": address, "packets": count} for address, count in sorted(endpoints.items())
        ],
    }


def ranking_tree() -> dict:
    """Store capture summaries, choose the busiest interface, and rank its addresses."""
    return {
        "type": "sequence",
        "children": [
            {
                "type": "action",
                "name": "collection_write",
                "args": {"collection": _COLLECTION, "records": {"$input": "summaries"}},
            },
            {
                "type": "action",
                "name": "collection_query",
                "args": {
                    "collection": _COLLECTION,
                    "where": [{"path": ["capture_id"], "value": {"$input": "capture_id"}}],
                    "order_by": [
                        {"path": ["packets"], "descending": True},
                        {"path": ["interface"]},
                    ],
                    "limit": 1,
                },
                "save_as": "busiest_capture",
            },
            {
                "type": "action",
                "name": "data_transform",
                "args": {
                    "value": {"$output": "busiest_capture"},
                    "steps": [
                        {"op": "get", "path": [0, "addresses"]},
                        {
                            "op": "sort",
                            "by": [
                                {"path": ["packets"], "descending": True},
                                {"path": ["address"]},
                            ],
                        },
                        {"op": "take", "limit": {"$input": "top"}},
                    ],
                },
                "save_as": "ip_ranking",
            },
        ],
    }


def _demo_pcap(*addresses: str) -> BytesIO:
    data = BytesIO()
    data.write(struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 101))
    destination = ipaddress.IPv4Address("203.0.113.5").packed
    for second, address in enumerate(addresses, start=1):
        packet = (
            b"\x45\x00\x00\x14" + bytes(8) + ipaddress.IPv4Address(address).packed + destination
        )
        data.write(struct.pack("<IIII", second, 0, len(packet), len(packet)))
        data.write(packet)
    data.seek(0)
    return data


async def _execute(url: str, summaries: list[dict], capture_id: str, top: int) -> dict:
    async with Client(StreamableHttpTransport(url), mode="2026-07-28") as client:
        task = await call_tool_task(
            client,
            "execute",
            {
                "tree": ranking_tree(),
                "inputs": {
                    "summaries": summaries,
                    "capture_id": capture_id,
                    "top": top,
                },
            },
        )
        result = (await task.result()).structured_content
    if result["status"] != "success":
        raise ValueError(json.dumps(result, indent=2))
    selected = result["outputs"]["busiest_capture"][0]
    return {
        "capture_id": capture_id,
        "interface": selected["interface"],
        "packets": selected["packets"],
        "ip_ranking": result["outputs"]["ip_ranking"],
    }


def _unix_time(value: str) -> Decimal:
    try:
        seconds = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("The timestamp must be a finite number") from exc
    if not seconds.is_finite():
        raise argparse.ArgumentTypeError("The timestamp must be a finite number")
    return seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", action="append", metavar="INTERFACE=FILE")
    source.add_argument("--demo", action="store_true", help="Analyze two synthetic pcap files")
    parser.add_argument("--config", help="Path to crew.toml")
    parser.add_argument("--url", help="Override the configured MCP URL")
    parser.add_argument("--start", type=_unix_time, help="Include packets from this Unix timestamp")
    parser.add_argument("--end", type=_unix_time, help="Exclude packets at or after this timestamp")
    parser.add_argument("--top", type=int, default=10, help="Maximum number of addresses to show")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")

    def summarize(interface: str, source: BinaryIO) -> dict:
        return {
            "interface": interface,
            "capture_id": capture_id,
            **summarize_pcap(source, start=args.start, end=args.end),
        }

    url = args.url or load_config(args.config).local_mcp_url()
    capture_id = uuid4().hex
    try:
        summaries = []
        if args.demo:
            summaries = [
                summarize("demo0", _demo_pcap("192.0.2.8")),
                summarize("demo1", _demo_pcap("192.0.2.7", "192.0.2.7", "192.0.2.8")),
            ]
        else:
            interfaces = set()
            for capture in args.capture:
                interface, sep, filename = capture.partition("=")
                if not sep or not interface or not filename:
                    raise ValueError("Supply each capture as INTERFACE=FILE")
                if interface in interfaces:
                    raise ValueError(
                        f"Supply one capture file per interface, got {interface!r} twice"
                    )
                with Path(filename).open("rb") as file:
                    summaries.append(summarize(interface, file))
                interfaces.add(interface)
        result = asyncio.run(_execute(url, summaries, capture_id, args.top))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"pcap: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
