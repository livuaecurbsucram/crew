"""Summarize protocol evidence in a recorded network incident."""

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from scapy.config import conf
from scapy.fields import FlagValue
from scapy.layers.dhcp import DHCP
from scapy.layers.dns import DNSRROPT
from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.layers.l2 import ARP, Ether

from crew.scapy_capture import CaptureArgs, Frame, InspectArgs, elapsed_ms, frames


def _header_row(frame: Frame) -> dict:
    row = {
        "number": frame.number,
        "time_ns": frame.time_ns,
        "wire_bytes": frame.wire_bytes,
        "captured_bytes": frame.captured_bytes,
        "linktype": frame.linktype,
        "interface": frame.interface,
        "layers": frame.layers,
    }
    if isinstance(frame.packet, Ether):
        row["ether"] = {"src": frame.packet.src, "dst": frame.packet.dst}
    if frame.interface_id is not None:
        row["section"], row["interface_id"] = frame.interface_id
    if frame.vlans:
        row["vlans"] = list(frame.vlans)
    if isinstance(arp := frame.packet.getlayer(ARP), ARP):
        row["arp"] = {
            "op": arp.op,
            "psrc": str(arp.psrc),
            "pdst": str(arp.pdst),
            "hwsrc": str(arp.hwsrc),
            "hwdst": str(arp.hwdst),
        }
    if (ip := frame.network) is not None:
        row.update(src=ip.src, dst=ip.dst, protocol=frame.protocol)
        row["hop_limit"] = ip.ttl if isinstance(ip, IP) else ip.hlim
    if isinstance(transport := frame.transport, (UDP, TCP)):
        row.update(sport=transport.sport, dport=transport.dport)
    if isinstance(transport, TCP):
        row["tcp"] = {
            "flags": str(transport.flags),
            "seq": transport.seq,
            "ack": transport.ack,
            "window": transport.window,
        }
    if (dns := frame.dns) is not None:
        row["dns"] = {
            "id": dns.id,
            "response": bool(dns.qr),
            "rcode": _rcode(dns),
            "questions": _questions(dns),
            "answer_count": dns.ancount,
        }
    if (error := _icmp_error(frame)) is not None:
        row["icmp_error"] = error
    if isinstance(dhcp := frame.packet.getlayer(DHCP), DHCP):
        for option in dhcp.options:
            if isinstance(option, tuple) and len(option) >= 2 and option[0] == "message-type":
                row["dhcp_message_type"] = option[1]
                break
    return row


def _field_selection(names: list[str]) -> list[tuple[str, str]]:
    if not names:
        return []
    supported = {
        (layer.__name__, field.name)
        for layer in conf.layers
        if layer.__name__ not in {"Raw", "Padding"}
        for field in layer.fields_desc
    }
    selected = []
    for name in names:
        layer, field = name.split(".")
        if (layer, field) not in supported:
            raise ValueError(f"Unknown header field {name}")
        selected.append((layer, field))
    return selected


def _field_values(frame: Frame, selected: list[tuple[str, str]]) -> dict:
    values = {}
    for layer_name, field_name in selected:
        layer = next((item for item in frame.stack if type(item).__name__ == layer_name), None)
        if layer is None or field_name not in layer.fields:
            continue
        value = layer.fields[field_name]
        if isinstance(value, FlagValue):
            value = int(value)
        if not isinstance(value, (int, float, str, type(None))):
            raise ValueError(f"{layer_name}.{field_name} is not a scalar header field")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{layer_name}.{field_name} is not a finite number")
        values[f"{layer_name}.{field_name}"] = value
    return values


def inspect_capture(args: InspectArgs) -> dict:
    selected = _field_selection(args.fields)
    rows = []
    count = 0
    for frame in frames(args):
        if args.offset <= count < args.offset + args.limit:
            row = _header_row(frame)
            if selected:
                row["fields"] = _field_values(frame, selected)
            rows.append(row)
        count += 1
    return {"matched_packets": count, "packets": rows}


def capture_summary(args: CaptureArgs) -> dict:
    layers = Counter()
    endpoints = Counter()
    interfaces = Counter()
    wire_bytes = captured_bytes = count = 0
    first = last = None
    for frame in frames(args):
        count += 1
        wire_bytes += frame.wire_bytes
        captured_bytes += frame.captured_bytes
        layers.update(set(frame.layers))
        if frame.interface is not None:
            interfaces[frame.interface] += 1
        if frame.network is not None:
            endpoints.update({frame.network.src, frame.network.dst})
        if frame.time_ns is not None:
            first = frame.time_ns if first is None else min(first, frame.time_ns)
            last = frame.time_ns if last is None else max(last, frame.time_ns)
    return {
        "packets": count,
        "wire_bytes": wire_bytes,
        "captured_bytes": captured_bytes,
        "first_ns": first,
        "last_ns": last,
        "layer_counts": dict(sorted(layers.items())),
        "endpoint_counts": dict(sorted(endpoints.items())),
        "interface_counts": dict(interfaces),
    }


def flow_stats(args: CaptureArgs) -> list[dict]:
    flows = {}
    for frame in frames(args):
        if frame.network is None:
            continue
        src, dst = frame.endpoints
        a, b = sorted((src, dst))
        key = (frame.protocol, a, b)
        if key not in flows:
            flows[key] = {
                "protocol": frame.protocol,
                "a": {"ip": a[0], "port": a[1]},
                "b": {"ip": b[0], "port": b[1]},
                "packets": 0,
                "wire_bytes": 0,
                "a_to_b": 0,
                "b_to_a": 0,
            }
        flow = flows[key]
        flow["packets"] += 1
        flow["wire_bytes"] += frame.wire_bytes
        flow["a_to_b" if src == a else "b_to_a"] += 1
    return sorted(flows.values(), key=lambda item: -item["wire_bytes"])


def _questions(dns) -> list[dict]:
    return [
        {
            "name": question.qname.decode("ascii", "backslashreplace"),
            "type": question.qtype,
            "class": question.qclass,
        }
        for question in dns.qd
        if hasattr(question, "qname")
    ]


_DNS_CODES = {
    0: "NOERROR",
    1: "FORMERR",
    2: "SERVFAIL",
    3: "NXDOMAIN",
    4: "NOTIMP",
    5: "REFUSED",
    16: "BADVERS",
}


def _rcode(dns) -> int:
    extension = next((rr.extrcode for rr in dns.ar if isinstance(rr, DNSRROPT)), 0)
    return (extension << 4) | dns.rcode


def dns_transactions(args: CaptureArgs) -> list[dict]:
    """Match observed questions and replies in capture order, including retries."""
    pending = {}
    records = []
    for frame in frames(args):
        dns = frame.dns
        if dns is None:
            continue
        src, dst = frame.endpoints
        client, server = (dst, src) if dns.qr else (src, dst)
        questions = _questions(dns)
        signature = tuple((q["name"].lower(), q["type"], q["class"]) for q in questions)
        connection = (frame.protocol, client, server, dns.id, dns.opcode)
        key = (*connection, signature)
        if dns.qr and not signature and key not in pending:
            # A server may omit the question in an error. Match only an unambiguous request.
            candidates = [candidate for candidate in pending if candidate[:-1] == connection]
            if len(candidates) == 1:
                key = candidates[0]
        if not dns.qr and key in pending:
            pending[key][0]["query_count"] += 1
            continue
        if dns.qr and key in pending:
            row, first_ns = pending.pop(key)
        else:
            row = {
                "id": dns.id,
                "client": client[0],
                "client_port": client[1],
                "server": server[0],
                "server_port": server[1],
                "transport": frame.protocol,
                "questions": questions,
                "query_packet": None,
                "response_packet": None,
                "query_count": 0,
                "status": "response_only",
                "rcode": None,
                "answer_count": None,
                "latency_ms": None,
                "truncated": None,
            }
            records.append(row)
            first_ns = None
        if dns.qr:
            code = _rcode(dns)
            row.update(
                response_packet=frame.number,
                rcode=_DNS_CODES.get(code, str(code)),
                answer_count=dns.ancount,
                truncated=bool(dns.tc),
                latency_ms=elapsed_ms(first_ns, frame.time_ns),
            )
            if row["query_count"]:
                row["status"] = "answered"
        else:
            row.update(query_packet=frame.number, query_count=1, status="unanswered")
            pending[key] = row, frame.time_ns
    return records


@dataclass
class _Handshake:
    row: dict[str, Any]
    start_ns: int | None
    server_ack: int | None = None


def tcp_handshakes(args: CaptureArgs) -> list[dict]:
    """Correlate opening exchanges by endpoint tuple and TCP sequence space."""
    pending = {}
    rows = []
    for frame in frames(args):
        tcp = frame.transport
        if not isinstance(tcp, TCP):
            continue
        src, dst = frame.endpoints
        flags = int(tcp.flags)
        syn, ack, rst = bool(flags & 2), bool(flags & 16), bool(flags & 4)
        if syn and not ack and not rst:
            key = (src, dst, (tcp.seq + 1) % (2**32))
            if key in pending:
                pending[key].row["syn_count"] += 1
                continue
            row = {
                "client": src[0],
                "client_port": src[1],
                "server": dst[0],
                "server_port": dst[1],
                "syn_packet": frame.number,
                "syn_count": 1,
                "syn_ack_packet": None,
                "final_packet": None,
                "status": "syn_only",
                "syn_ack_ms": None,
                "handshake_ms": None,
            }
            rows.append(row)
            pending[key] = _Handshake(row, frame.time_ns)
            continue
        reply_key = (dst, src, tcp.ack)
        if ack and (syn or rst) and reply_key in pending:
            attempt = pending[reply_key]
            if rst:
                attempt.row.update(status="reset", final_packet=frame.number)
                del pending[reply_key]
            elif attempt.server_ack is None:
                attempt.server_ack = (tcp.seq + 1) % (2**32)
                attempt.row.update(
                    status="syn_ack_seen",
                    syn_ack_packet=frame.number,
                    syn_ack_ms=elapsed_ms(attempt.start_ns, frame.time_ns),
                )
            continue
        key = (src, dst, tcp.seq)
        if (attempt := pending.get(key)) is None or attempt.server_ack is None:
            continue
        if rst or (ack and not syn and tcp.ack == attempt.server_ack):
            status = "reset" if rst else "established"
            attempt.row.update(status=status, final_packet=frame.number)
            if not rst:
                attempt.row["handshake_ms"] = elapsed_ms(attempt.start_ns, frame.time_ns)
            del pending[key]
    return rows


_ICMP4_ERRORS = {
    3: "destination_unreachable",
    4: "source_quench",
    5: "redirect",
    11: "time_exceeded",
    12: "parameter_problem",
}
_ICMP6_ERRORS = {
    1: "destination_unreachable",
    2: "packet_too_big",
    3: "time_exceeded",
    4: "parameter_problem",
}


def _icmp_error(frame: Frame) -> dict | None:
    icmp = frame.transport
    if isinstance(icmp, ICMP):
        kind = _ICMP4_ERRORS.get(icmp.type)
        if icmp.type == 3 and icmp.code == 4:
            kind = "fragmentation_needed"
    elif frame.protocol == "ICMPv6":
        kind = _ICMP6_ERRORS.get(icmp.type)
    else:
        return None
    if kind is None:
        return None
    mtu = None
    if kind == "fragmentation_needed":
        mtu = icmp.nexthopmtu or None
    elif kind == "packet_too_big":
        mtu = icmp.mtu
    quoted = None
    inner = icmp.payload
    if isinstance(inner, (IP, IPv6)):
        quoted = {"src": inner.src, "dst": inner.dst}
        transport = inner.payload
        while type(transport).__name__.startswith("IPv6ExtHdr"):
            transport = transport.payload
        if isinstance(transport, (TCP, UDP)):
            quoted.update(sport=transport.sport, dport=transport.dport)
    return {
        "packet": frame.number,
        "reporter": frame.network.src,
        "recipient": frame.network.dst,
        "type": icmp.type,
        "code": icmp.code,
        "kind": kind,
        "mtu": mtu,
        "quoted": quoted,
    }


def icmp_errors(args: CaptureArgs) -> list[dict]:
    return [error for frame in frames(args) if (error := _icmp_error(frame)) is not None]
