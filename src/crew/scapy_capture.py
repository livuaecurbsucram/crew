"""Read and select records from captures supplied as MCP inputs."""

import base64
import binascii
import gzip
import struct
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from ipaddress import ip_address
from typing import Annotated, Self

from pydantic import BaseModel, Field, field_validator, model_validator
from scapy.config import conf
from scapy.error import Scapy_Exception
from scapy.layers import all as _layers  # noqa: F401 - register Scapy's standard dissectors
from scapy.layers.dns import DNS
from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.layers.l2 import Dot1Q
from scapy.packet import NoPayload, Packet, Raw
from scapy.utils import RawPcapNgReader, RawPcapReader

MAX_BYTES = 2 * 1024 * 1024
MAX_PACKETS = 4096
_NANO = 1_000_000_000


def elapsed_ms(start_ns: int | None, end_ns: int | None) -> float | None:
    if start_ns is None or end_ns is None or end_ns < start_ns:
        return None
    return (end_ns - start_ns) / 1_000_000


class CaptureInput(BaseModel):
    capture_b64: Annotated[
        str,
        Field(
            min_length=1,
            max_length=4 * ((MAX_BYTES + 2) // 3),
            description="Base64 contents of a pcap or pcapng file, optionally gzip compressed.",
        ),
    ]


class CaptureArgs(CaptureInput):
    host: str | None = Field(None, description="Match either outer IP endpoint (literal address).")
    port: Annotated[int, Field(ge=0, le=65535)] | None = Field(
        None, description="Match either outer TCP or UDP port."
    )
    layer: str | None = Field(None, min_length=1, max_length=100, description="Scapy layer name.")
    interface: str | None = Field(
        None, min_length=1, max_length=255, description="Recorded pcapng interface name."
    )
    vlan: int | None = Field(None, ge=0, le=4095, description="Match a recorded VLAN tag ID.")
    start_ns: int | None = Field(None, description="Inclusive Unix timestamp in nanoseconds.")
    end_ns: int | None = Field(None, description="Exclusive Unix timestamp in nanoseconds.")

    @field_validator("host")
    @classmethod
    def normalize_host(cls, host: str | None) -> str | None:
        return str(ip_address(host)) if host is not None else None

    @model_validator(mode="after")
    def check_window(self) -> Self:
        if self.start_ns is not None and self.end_ns is not None and self.start_ns >= self.end_ns:
            raise ValueError("end_ns must be greater than start_ns")
        return self


class InspectArgs(CaptureArgs):
    offset: int = Field(0, ge=0, description="Skip this many matching packets.")
    limit: int = Field(50, ge=1, le=256, description="Maximum packet header rows to return.")
    fields: list[Annotated[str, Field(max_length=120, pattern=r"^[A-Za-z]\w*\.[A-Za-z]\w*$")]] = (
        Field(
            default_factory=list,
            max_length=16,
            description="Optional scalar header fields such as IP.ttl and TCP.window.",
        )
    )


def _capture_bytes(encoded: str) -> bytes:
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("capture_b64 must contain valid base64") from exc
    if len(data) > MAX_BYTES:
        raise ValueError(f"Capture exceeds {MAX_BYTES} bytes")
    if data.startswith(b"\x1f\x8b"):
        try:
            with gzip.GzipFile(fileobj=BytesIO(data)) as compressed:
                data = compressed.read(MAX_BYTES + 1)
        except (EOFError, OSError, zlib.error) as exc:
            raise ValueError("Invalid gzip capture") from exc
        if len(data) > MAX_BYTES:
            raise ValueError(f"Decompressed capture exceeds {MAX_BYTES} bytes")
        if data.startswith(b"\x1f\x8b"):
            raise ValueError("Nested gzip captures are unsupported")
    return data


class _CaptureStream(BytesIO):
    """Scapy treats short reads as EOF. A short read inside a record is corruption."""

    def read(self, size: int = -1) -> bytes:
        result = super().read(size)
        if size >= 0 and len(result) < size:
            raise ValueError("Truncated capture file")
        return result


@dataclass
class Frame:
    number: int
    time_ns: int | None
    wire_bytes: int
    captured_bytes: int
    linktype: int
    interface: str | None
    packet: Packet
    interface_id: tuple[int, int] | None

    @cached_property
    def stack(self) -> list[Packet]:
        layers = []
        layer = self.packet
        while not isinstance(layer, NoPayload):
            layers.append(layer)
            layer = layer.payload
        return layers

    @cached_property
    def layers(self) -> list[str]:
        return [type(layer).__name__ for layer in self.stack]

    @cached_property
    def vlans(self) -> tuple[int, ...]:
        return tuple(layer.vlan for layer in self.stack if isinstance(layer, Dot1Q))

    @cached_property
    def network(self) -> IP | IPv6 | None:
        return next((layer for layer in self.stack if isinstance(layer, (IP, IPv6))), None)

    @cached_property
    def transport(self) -> Packet | None:
        if self.network is None:
            return None
        layer = self.network.payload
        while type(layer).__name__.startswith("IPv6ExtHdr"):
            layer = layer.payload
        return layer if not isinstance(layer, NoPayload) else None

    @property
    def dns(self) -> DNS | None:
        transport = self.transport
        if isinstance(transport, (UDP, TCP)) and isinstance(transport.payload, DNS):
            return transport.payload
        return None

    @property
    def endpoints(self) -> tuple[tuple[str, int | None], tuple[str, int | None]]:
        ip = self.network
        if ip is None:
            raise ValueError("Frame has no network endpoints")
        transport = self.transport
        ports = isinstance(transport, (TCP, UDP))
        return (ip.src, transport.sport if ports else None), (
            ip.dst,
            transport.dport if ports else None,
        )

    @property
    def protocol(self) -> str:
        if isinstance(self.transport, (UDP, TCP, ICMP)):
            return type(self.transport).__name__
        if isinstance(self.network, IPv6) and type(self.transport).__name__.startswith("ICMPv6"):
            return "ICMPv6"
        # Track the outer IP protocol even for fragments with no transport header.
        if isinstance(self.network, IPv6):
            layer = self.network
            while type(layer.payload).__name__.startswith("IPv6ExtHdr"):
                layer = layer.payload
            return f"IP/{layer.nh}"
        return f"IP/{self.network.proto}" if self.network is not None else "non-IP"

    def matches(self, args: CaptureArgs) -> bool:
        if args.interface is not None and self.interface != args.interface:
            return False
        if args.vlan is not None and args.vlan not in self.vlans:
            return False
        if args.start_ns is not None and (self.time_ns is None or self.time_ns < args.start_ns):
            return False
        if args.end_ns is not None and (self.time_ns is None or self.time_ns >= args.end_ns):
            return False
        if args.layer and not any(name.casefold() == args.layer.casefold() for name in self.layers):
            return False
        if args.host and (
            self.network is None or args.host not in (self.network.src, self.network.dst)
        ):
            return False
        if args.port is not None:
            return isinstance(self.transport, (UDP, TCP)) and args.port in (
                self.transport.sport,
                self.transport.dport,
            )
        return True


def _dissect(raw: bytes, linktype: int) -> Packet:
    decoder = conf.l2types.num2layer.get(linktype, Raw)
    try:
        return decoder(raw) if raw else Raw(raw)
    except Exception:  # noqa: BLE001 - Like PcapReader, retain undecodable frames as raw data.
        return Raw(raw)


def _section(block: bytes) -> bytes:
    # A selection may change a section's byte length. -1 means unspecified in either byte order.
    return block[:16] + b"\xff" * 8 + block[24:]


@dataclass
class _Record:
    data: bytes
    linktype: int
    time_ns: int | None
    wire_bytes: int
    interface: str | None = None
    interface_id: tuple[int, int] | None = None


type _Chunks = Iterator[tuple[bytes, _Record | None]]


def _pcap_chunks(data: bytes, reader: RawPcapReader) -> _Chunks:
    stream = reader.f
    if struct.unpack_from(reader.endian + "HH", data, 4) != (2, 4):
        raise ValueError("Unsupported pcap version")
    yield data[: stream.tell()], None
    units = _NANO if reader.nano else 1_000_000
    linktype = reader.linktype & 0xFFFF
    while (start := stream.tell()) < len(data):
        _, meta = reader._read_packet(size=MAX_BYTES)
        block = data[start : stream.tell()]
        # RawPcapReader can truncate jumbo records in its return value while advancing over
        # all the bytes. Use the original record body for both dissection and export.
        raw = block[16:]
        if meta.caplen != len(raw) or meta.caplen > reader.snaplen:
            raise ValueError("Invalid pcap captured length")
        if meta.usec >= units:
            raise ValueError("Invalid pcap timestamp fraction")
        time_ns = meta.sec * _NANO + meta.usec * (_NANO // units)
        yield block, _Record(raw, linktype, time_ns, meta.wirelen)


def _ng_packet(reader, kind, block, raw, meta, offsets, section) -> _Record:
    if kind == 3:  # Simple Packet Block, always interface zero and no timestamp
        interface_id = 0
        snaplen = reader.interfaces[0][1] or meta.wirelen
        caplen = min(snaplen, meta.wirelen)
        if len(block) != 16 + ((caplen + 3) // 4) * 4:
            raise ValueError("Invalid pcapng simple packet length")
        raw = block[12 : 12 + caplen]
        time_ns = None
    else:  # Obsolete Packet Block (2) or Enhanced Packet Block (6)
        id_format = "H" if kind == 2 else "I"
        interface_id = struct.unpack_from(reader.endian + id_format, block, 8)[0]
        caplen = struct.unpack_from(reader.endian + "I", block, 20)[0]
        if len(raw) != caplen:
            raise ValueError("Invalid pcapng captured length")
        ticks = (meta.tshigh << 32) + meta.tslow
        time_ns = offsets[interface_id] * _NANO + ticks * _NANO // meta.tsresol
    name = reader.interfaces[interface_id][2].get("name")
    interface = name.decode("utf-8", "replace") if name is not None else None
    return _Record(raw, meta.linktype, time_ns, meta.wirelen, interface, (section, interface_id))


def _pcapng_chunks(data: bytes, reader: RawPcapNgReader) -> _Chunks:
    stream = reader.f
    yield _section(data[: stream.tell()]), None
    offsets = []
    section = 0
    # An analysis request must not install a capture's decryption keys into Scapy's
    # process-wide TLS configuration. Process and interface blocks are scoped to this reader.
    reader.blocktypes.pop(10, None)
    while (start := stream.tell()) < len(data):
        record = reader._read_block(size=MAX_BYTES)
        block = data[start : stream.tell()]
        kind = struct.unpack_from(reader.endian + "I", block)[0]
        if kind == 0x0A0D0D0A:
            section += 1
            reader.interfaces.clear()
            reader.process_information.clear()
            offsets.clear()
            yield _section(block), None
        elif kind == 1:  # Interface Description Block
            options = reader._read_options(block[16:-4])
            offset = options.get(14, bytes(8))  # if_tsoffset, signed seconds
            offsets.append(struct.unpack(reader.endian + "q", offset)[0])
            yield block, None
        elif kind == 0x80000001:  # Process Information Block referenced by packet options
            yield block, None
        elif kind in (2, 3, 6):
            if record is None:
                raise ValueError("Invalid pcapng packet interface")
            yield block, _ng_packet(reader, kind, block, *record, offsets, section)


def capture_records(args: CaptureArgs) -> Iterator[tuple[bytes, Frame | None]]:
    """Yield capture headers and matching records with their original framing."""
    data = _capture_bytes(args.capture_b64)
    try:
        with RawPcapReader(_CaptureStream(data)) as reader:
            chunks = (
                _pcapng_chunks(data, reader)
                if isinstance(reader, RawPcapNgReader)
                else _pcap_chunks(data, reader)
            )
            number = 0
            for block, record in chunks:
                if record is None:
                    yield block, None
                    continue
                number += 1
                if number > MAX_PACKETS:
                    raise ValueError(f"Capture exceeds {MAX_PACKETS} packets")
                if len(record.data) > record.wire_bytes:
                    raise ValueError("Captured length exceeds original wire length")
                frame = Frame(
                    number,
                    record.time_ns,
                    record.wire_bytes,
                    len(record.data),
                    record.linktype,
                    record.interface,
                    _dissect(record.data, record.linktype),
                    record.interface_id,
                )
                if frame.matches(args):
                    yield block, frame
    except (Scapy_Exception, EOFError, struct.error) as exc:
        raise ValueError("Invalid or truncated pcap/pcapng capture") from exc


def frames(args: CaptureArgs) -> Iterator[Frame]:
    return (frame for _, frame in capture_records(args) if frame is not None)


def filter_capture(args: CaptureArgs) -> str:
    return base64.b64encode(b"".join(block for block, _ in capture_records(args))).decode("ascii")
