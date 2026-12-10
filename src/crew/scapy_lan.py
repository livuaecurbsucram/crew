"""Passive address-assignment and reachability diagnostics."""

from collections import defaultdict, deque
from ipaddress import IPv4Address

from scapy.layers.dhcp import BOOTP, DHCP, DHCPTypes
from scapy.layers.inet import ICMP, UDP
from scapy.layers.inet6 import ICMPv6EchoReply, ICMPv6EchoRequest
from scapy.layers.l2 import ARP

from crew.scapy_capture import CaptureArgs, Frame, elapsed_ms, frames


def _location(frame: Frame) -> dict:
    interface_id = frame.interface_id
    return {
        "interface": frame.interface,
        "section": interface_id[0] if interface_id else None,
        "interface_id": interface_id[1] if interface_id else None,
        "vlans": list(frame.vlans),
    }


def arp_claims(args: CaptureArgs) -> list[dict]:
    observations = defaultdict(dict)
    locations = {}
    for frame in frames(args):
        arp = frame.packet.getlayer(ARP)
        if arp is None or (arp.hwtype, arp.ptype, arp.hwlen, arp.plen) != (1, 0x0800, 6, 4):
            continue
        if arp.op not in (1, 2) or IPv4Address(arp.psrc).is_unspecified:
            continue
        key = (frame.interface_id, frame.vlans, arp.psrc)
        locations[key] = _location(frame)
        senders = observations[key]
        sender = senders.setdefault(
            arp.hwsrc, {"mac": arp.hwsrc, "packets": 0, "first_packet": frame.number}
        )
        sender["packets"] += 1
    return [
        {
            **locations[key],
            "ip": key[2],
            "senders": list(senders.values()),
            "multiple_senders": len(senders) > 1,
        }
        for key, senders in observations.items()
    ]


def dhcp_exchanges(args: CaptureArgs) -> list[dict]:
    exchanges = []
    pending = {}
    for frame in frames(args):
        transport = frame.transport
        if not isinstance(transport, UDP) or not isinstance(bootp := transport.payload, BOOTP):
            continue
        if not isinstance(dhcp := bootp.payload, DHCP):
            continue
        options = {
            opt[0]: opt[1] for opt in dhcp.options if isinstance(opt, tuple) and len(opt) >= 2
        }
        message = DHCPTypes.get(options.get("message-type"))
        if message is None:
            continue
        client = bootp.chaddr[: bootp.hlen].hex(":")
        key = (frame.interface_id, frame.vlans, bootp.xid, client)
        if key not in pending:
            row = {
                **_location(frame),
                "transaction_id": bootp.xid,
                "client_hardware": client,
                "events": [],
                "status": message,
                "assigned_ip": None,
                "lease_seconds": None,
                "elapsed_ms": None,
            }
            exchanges.append(row)
            pending[key] = row, frame.time_ns
        row, first_ns = pending[key]
        event = {
            "packet": frame.number,
            "message": message,
            "server_id": options.get("server_id"),
            "requested_ip": options.get("requested_addr"),
            "offered_ip": bootp.yiaddr if bootp.yiaddr != "0.0.0.0" else None,
        }
        row["events"].append(event)
        row["status"] = message
        if message in {"ack", "nak", "release", "decline"}:
            if message == "ack":
                row.update(assigned_ip=event["offered_ip"], lease_seconds=options.get("lease_time"))
            row["elapsed_ms"] = elapsed_ms(first_ns, frame.time_ns)
            del pending[key]
    return exchanges


def echo_exchanges(args: CaptureArgs) -> list[dict]:
    pending = defaultdict(deque)
    rows = []
    for frame in frames(args):
        icmp = frame.transport
        if isinstance(icmp, ICMP) and icmp.type in (0, 8):
            reply = icmp.type == 0
        elif isinstance(icmp, ICMPv6EchoRequest):
            reply = isinstance(icmp, ICMPv6EchoReply)
        else:
            continue
        src, dst = frame.network.src, frame.network.dst
        client, peer = (dst, src) if reply else (src, dst)
        key = (frame.interface_id, client, peer, icmp.id, icmp.seq)
        if reply and pending.get(key):
            row, start_ns = pending[key].popleft()
            row.update(
                status="answered",
                reply_packet=frame.number,
                rtt_ms=elapsed_ms(start_ns, frame.time_ns),
            )
            continue
        row = {
            "client": client,
            "peer": peer,
            "id": icmp.id,
            "seq": icmp.seq,
            "request_packet": None if reply else frame.number,
            "reply_packet": frame.number if reply else None,
            "rtt_ms": None,
            "status": "reply_only" if reply else "unanswered",
        }
        rows.append(row)
        if not reply:
            pending[key].append((row, frame.time_ns))
    return rows
