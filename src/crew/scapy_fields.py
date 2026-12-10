"""Expose recorded Scapy field values, including repeated layers and nested records."""

import math
from collections.abc import Iterator
from decimal import Decimal
from uuid import UUID

from pydantic import Field
from scapy.asn1.asn1 import ASN1_Object
from scapy.fields import FlagValue
from scapy.packet import NoPayload, Packet

from crew.scapy_capture import MAX_PACKETS, CaptureArgs, CaptureInput, frames


class PacketFieldsArgs(CaptureInput):
    packet_number: int = Field(
        ge=1, le=MAX_PACKETS, description="One-based record number in the supplied capture."
    )
    layer_name: str | None = Field(
        None,
        min_length=1,
        max_length=100,
        description="Match a layer class by name, including nested records such as DNSRR. Case-insensitive.",
    )
    field_name: str | None = Field(
        None,
        min_length=1,
        max_length=100,
        description="Match a field across layers. To get only IPv4 destinations, use layer_name='IP' and field_name='dst'.",
    )
    offset: int = Field(0, ge=0, description="Skip this many matching field values.")
    limit: int = Field(100, ge=1, le=256, description="Maximum field values to return.")


type _Path = list[str | int]
type _Row = tuple[str, str, _Path, object]


def _display(value: object) -> object:
    if isinstance(value, bytes):
        sample = value[:128]
        text = sample.decode("ascii") if sample.isascii() else None
        preview = (
            {"text": text} if text is not None and text.isprintable() else {"hex": sample.hex()}
        )
        return {"bytes": len(value), **preview}
    if isinstance(value, str) and len(value) > 256:
        return {"characters": len(value), "text": value[:256]}
    if isinstance(value, FlagValue):
        return int(value)
    if isinstance(value, (Decimal, UUID)) or (
        isinstance(value, float) and not math.isfinite(value)
    ):
        return str(value)
    if value is None or isinstance(value, (int, str, float, bool)):
        return value
    # Some protocol fields contain Scapy-specific objects with no JSON scalar representation.
    return {"type": type(value).__name__}


def _values(layer: str, name: str, value: object, path: _Path, depth: int) -> Iterator[_Row]:
    if depth >= 32:
        yield layer, name, path, {"omitted": "nesting limit"}
    elif isinstance(value, Packet):
        while not isinstance(value, NoPayload):
            yield from _layer_fields(value, path, depth + 1)
            value = value.payload
            path = [*path, "payload"]
    elif isinstance(value, (list, tuple)):
        if not value:
            yield layer, name, path, []
        for index, item in enumerate(value):
            yield from _values(layer, name, item, [*path, index], depth + 1)
    elif isinstance(value, dict):
        if not value:
            yield layer, name, path, {}
        for key, item in value.items():
            yield from _values(layer, name, item, [*path, str(key)], depth + 1)
    elif isinstance(value, ASN1_Object):
        yield from _values(layer, name, value.val, path, depth + 1)
    else:
        yield layer, name, path, _display(value)


def _layer_fields(packet: Packet, path: _Path, depth: int) -> Iterator[_Row]:
    layer = type(packet).__name__
    for name, value in packet.fields.items():
        yield from _values(layer, name, value, [*path, layer, name], depth)


def packet_fields(args: PacketFieldsArgs) -> dict:
    # Consume the entire reader so a bad tail or an over-limit capture cannot yield a success.
    frame = None
    for record in frames(CaptureArgs(capture_b64=args.capture_b64)):
        if record.number == args.packet_number:
            frame = record
    if frame is None:
        raise ValueError(f"Capture has no packet numbered {args.packet_number}")

    wanted_layer = args.layer_name.casefold() if args.layer_name else None
    wanted_field = args.field_name.casefold() if args.field_name else None
    rows = []
    count = 0
    for index, packet in enumerate(frame.stack):
        for layer, name, path, value in _layer_fields(packet, [index], 0):
            if wanted_layer and layer.casefold() != wanted_layer:
                continue
            if wanted_field and name.casefold() != wanted_field:
                continue
            if args.offset <= count < args.offset + args.limit:
                rows.append({"layer": layer, "field": name, "path": path, "value": value})
            count += 1
    return {
        "packet_number": frame.number,
        "layers": frame.layers,
        "matched_fields": count,
        "fields": rows,
    }
