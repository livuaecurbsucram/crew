"""Built-in Scapy actions for packet capture analysis and local network diagnostics."""

import asyncio
from collections.abc import Awaitable, Callable
from ipaddress import IPv4Address, ip_address
from typing import Literal

from pydantic import BaseModel, Field, JsonValue, field_validator
from scapy.arch import read_routes, read_routes6
from scapy.config import conf
from scapy.route import Route
from scapy.route6 import Route6

from crew.registry import ActionRegistry
from crew.scapy_capture import CaptureArgs, InspectArgs, filter_capture
from crew.scapy_diagnostics import (
    capture_summary,
    dns_transactions,
    flow_stats,
    icmp_errors,
    inspect_capture,
    tcp_handshakes,
)
from crew.scapy_fields import PacketFieldsArgs, packet_fields
from crew.scapy_lan import arp_claims, dhcp_exchanges, echo_exchanges


class LayerArgs(BaseModel):
    name: str = Field(
        "", max_length=100, description="Case-insensitive layer class name substring."
    )


def layer_fields(args: LayerArgs) -> list[dict]:
    return [
        {"layer": layer.__name__, "fields": [field.name for field in layer.fields_desc]}
        for layer in sorted(conf.layers, key=lambda layer: layer.__name__)
        if args.name.casefold() in layer.__name__.casefold()
    ]


class InterfacesArgs(BaseModel):
    pass


def interfaces(args: InterfacesArgs) -> list[dict]:
    # Read each OS provider into a fresh mapping. Reloading conf.ifaces would mutate every caller.
    devices = {}
    for provider in conf.ifaces.providers.values():
        devices.update(provider.load())
    return [
        {
            "name": iface.name,
            "index": iface.index,
            "mac": iface.mac,
            "ipv4": sorted(iface.ips[4]),
            "ipv6": sorted(iface.ips[6]),
        }
        for iface in sorted(devices.values(), key=lambda iface: (iface.name, iface.index))
    ]


class RoutesArgs(BaseModel):
    family: Literal["ipv4", "ipv6", "both"] = "both"


def route_table(args: RoutesArgs) -> list[dict]:
    rows = []
    if args.family != "ipv6":
        for network, mask, gateway, iface, source, metric in read_routes():
            rows.append(
                {
                    "family": "ipv4",
                    "network": f"{IPv4Address(network)}/{mask.bit_count()}",
                    "gateway": gateway,
                    "interface": str(iface),
                    "sources": [source],
                    "metric": metric,
                }
            )
    if args.family != "ipv4":
        for network, prefix, gateway, iface, sources, metric in read_routes6():
            rows.append(
                {
                    "family": "ipv6",
                    "network": f"{network}/{prefix}",
                    "gateway": gateway,
                    "interface": str(iface),
                    "sources": list(sources),
                    "metric": metric,
                }
            )
    return rows


class RouteArgs(BaseModel):
    destination: str = Field(description="One literal IPv4 or IPv6 address.")

    @field_validator("destination")
    @classmethod
    def literal_address(cls, value: str) -> str:
        return str(ip_address(value))


def route_lookup(args: RouteArgs) -> dict:
    table = Route() if ip_address(args.destination).version == 4 else Route6()
    interface, source, gateway = table.route(args.destination, verbose=0)
    return {
        "destination": args.destination,
        "interface": str(interface),
        "source": source,
        "gateway": gateway,
        "has_source": not ip_address(source).is_unspecified,
    }


def _in_thread[P](function: Callable[[P], JsonValue]) -> Callable[[P], Awaitable[JsonValue]]:
    async def handle(args: P) -> JsonValue:
        return await asyncio.to_thread(function, args)

    return handle


def register_scapy_actions(registry: ActionRegistry) -> None:
    registry.register(
        "scapy_arp_claims",
        "Diagnose conflicting IPv4 address ownership in a capture. Group observed ARP sender "
        "MAC addresses by IP address, capture interface and VLAN.",
        CaptureArgs,
        _in_thread(arp_claims),
    )
    registry.register(
        "scapy_dhcp_exchanges",
        "Trace recorded DHCPv4 address assignment by client and transaction, including offers, "
        "requests, acknowledgments, negative replies, lease time and assigned IP.",
        CaptureArgs,
        _in_thread(dhcp_exchanges),
    )
    registry.register(
        "scapy_echo_exchanges",
        "Measure round-trip time and unanswered pings from recorded ICMPv4 or ICMPv6 echo "
        "request/reply pairs in the supplied capture.",
        CaptureArgs,
        _in_thread(echo_exchanges),
    )
    registry.register(
        "scapy_read_capture",
        "Dissect recorded pcap or pcapng packets with Scapy. Return a page of packet header rows "
        "with layer names, addresses, VLANs, ports, TCP flags, DNS, ARP and DHCP metadata.",
        InspectArgs,
        _in_thread(inspect_capture),
    )
    registry.register(
        "scapy_packet_fields",
        "Dissect one recorded packet by its number. Inspect nested DNS resource record answers "
        "(rdata and TTL), protocol options and repeated inner/outer tunnel headers. Return ordered "
        "field paths and values from the Scapy dissectors, optionally by layer name and field name.",
        PacketFieldsArgs,
        _in_thread(packet_fields),
    )
    registry.register(
        "scapy_filter_capture",
        "Extract matching packets from a capture by time window, IP host, port, layer, interface or VLAN. "
        "Returns a base64 pcap or pcapng string for use as capture_b64 in later actions.",
        CaptureArgs,
        _in_thread(filter_capture),
    )
    registry.register(
        "scapy_capture_summary",
        "Summarize a recorded packet capture. Count packets and bytes, first and last timestamp, "
        "protocol layers, IP endpoints and named capture interfaces.",
        CaptureArgs,
        _in_thread(capture_summary),
    )
    registry.register(
        "scapy_flow_stats",
        "Rank bidirectional IP conversations in a packet capture by wire bytes. Return endpoints, "
        "ports, protocol, total traffic and directional packet counts for each flow.",
        CaptureArgs,
        _in_thread(flow_stats),
    )
    registry.register(
        "scapy_dns_transactions",
        "Diagnose DNS name resolution in a packet capture. Pair questions with replies and report "
        "resolver errors (NXDOMAIN, SERVFAIL), retries, unanswered queries and latency in ms.",
        CaptureArgs,
        _in_thread(dns_transactions),
    )
    registry.register(
        "scapy_tcp_handshakes",
        "Diagnose TCP connection setup in recorded traffic. Trace SYN retries, missing SYN-ACKs, "
        "resets, completed three-way handshakes and handshake latency in ms.",
        CaptureArgs,
        _in_thread(tcp_handshakes),
    )
    registry.register(
        "scapy_icmp_errors",
        "Diagnose path MTU, routing and reachability from recorded IPv4/IPv6 ICMP errors. "
        "Return quoted endpoints, fragmentation needed, packet too big MTU and time exceeded.",
        CaptureArgs,
        _in_thread(icmp_errors),
    )
    registry.register(
        "scapy_layer_fields",
        "List loaded Scapy protocol layer names and their header field names for dissection.",
        LayerArgs,
        _in_thread(layer_fields),
    )
    registry.register(
        "scapy_interfaces",
        "Read the Crew server's Scapy interface inventory with device indices, MAC and assigned IP addresses.",
        InterfacesArgs,
        _in_thread(interfaces),
    )
    registry.register(
        "scapy_route_table",
        "Read IPv4 and IPv6 routes visible to the Crew server, including gateways, metrics and interfaces.",
        RoutesArgs,
        _in_thread(route_table),
    )
    registry.register(
        "scapy_route_lookup",
        "Look up the Crew server's outgoing interface, source address and gateway for one literal "
        "destination IP using its local routing table.",
        RouteArgs,
        _in_thread(route_lookup),
    )
