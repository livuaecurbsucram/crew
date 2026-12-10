"""Small, reproducible offline traces with documented packet order and timing."""

from base64 import b64encode
from io import BytesIO

from scapy.layers.dhcp import BOOTP, DHCP
from scapy.layers.dns import DNS, DNSQR, DNSRR
from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.layers.inet6 import ICMPv6PacketTooBig, IPv6
from scapy.layers.l2 import ARP, Dot1Q, Ether
from scapy.utils import RawPcapWriter

CLIENT = "192.0.2.10"
OTHER = "192.0.2.11"
RESOLVER = "192.0.2.53"
SERVICE = "198.51.100.20"
EPOCH = 1_700_000_000


def lan_incident() -> str:
    client_hw = bytes.fromhex("02000000000a")

    def lease(message, server):
        ip = IP(src=RESOLVER if server else "0.0.0.0", dst="255.255.255.255")
        udp = UDP(sport=67 if server else 68, dport=68 if server else 67)
        bootp = BOOTP(
            op=2 if server else 1, xid=112, chaddr=client_hw, yiaddr=CLIENT if server else "0.0.0.0"
        )
        options = [("message-type", message)]
        if server:
            options.extend([("server_id", RESOLVER), ("lease_time", 3600)])
        return Dot1Q(vlan=10) / ip / udp / bootp / DHCP(options=[*options, "end"])

    def claim(mac, vlan=10):
        return Dot1Q(vlan=vlan) / ARP(op=2, psrc=CLIENT, hwsrc=mac, pdst=RESOLVER)

    ping = IP(src=RESOLVER, dst=CLIENT) / ICMP(type=8, id=17, seq=1)
    pong = IP(src=CLIENT, dst=RESOLVER) / ICMP(type=0, id=17, seq=1)
    return b64encode(
        capture_bytes(
            [
                (0, lease("discover", False)),
                (5, lease("offer", True)),
                (10, lease("request", False)),
                (15, lease("ack", True)),
                (20, claim(client_hw.hex(":"))),
                (25, claim("02:00:00:00:00:0b")),
                (30, claim("02:00:00:00:00:0c", 20)),
                (35, ping),
                (45, pong),
                (52, IP(src=RESOLVER, dst=CLIENT) / ICMP(type=8, id=17, seq=2)),
            ]
        )
    ).decode()


def capture_bytes(packets) -> bytes:
    """Packets are (milliseconds since EPOCH, network layer) in capture order."""
    buffer = BytesIO()
    with RawPcapWriter(buffer, linktype=1, nano=True) as writer:
        writer.write_header(None)
        for offset, packet in packets:
            frame = bytes(Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") / packet)
            writer.write_packet(frame, sec=EPOCH, usec=offset * 1_000_000)
        return buffer.getvalue()


def service_incident() -> str:
    name = DNSQR(qname="app.example.")
    query = IP(src=CLIENT, dst=RESOLVER) / UDP(sport=53000, dport=53) / DNS(id=7, qd=name)
    reply = (
        IP(src=RESOLVER, dst=CLIENT)
        / UDP(sport=53, dport=53000)
        / DNS(id=7, qr=1, qd=name, an=DNSRR(rrname=name.qname, rdata=SERVICE))
    )
    syn = IP(src=CLIENT, dst=SERVICE) / TCP(sport=40000, dport=443, seq=10, flags="S")
    reset = IP(src=SERVICE, dst=CLIENT) / TCP(sport=443, dport=40000, ack=11, flags="RA")
    unrelated = IP(src=OTHER, dst=RESOLVER) / UDP(sport=53000, dport=53) / DNS(id=7, qd=name)
    return b64encode(
        capture_bytes(
            [(0, unrelated), (5, query), (25, reply), (30, syn), (130, syn), (140, reset)]
        )
    ).decode()


def path_mtu_incident() -> str:
    router = "203.0.113.1"
    quoted4 = IP(src=CLIENT, dst=SERVICE, flags="DF") / UDP(sport=42000, dport=443)
    v4 = IP(src=router, dst=CLIENT) / ICMP(type=3, code=4, nexthopmtu=1400) / quoted4
    quoted6 = IPv6(src="2001:db8::10", dst="2001:db8::20") / UDP(sport=43000, dport=443)
    v6 = IPv6(src="2001:db8::1", dst="2001:db8::10") / ICMPv6PacketTooBig(mtu=1280) / quoted6
    expired = IP(src=router, dst=CLIENT) / ICMP(type=11, code=0) / quoted4
    return b64encode(
        capture_bytes([(0, quoted4), (5, v4), (8, quoted6), (19, v6), (22, expired)])
    ).decode()


def overlay_incident() -> str:
    from scapy.layers.vxlan import VXLAN

    question = DNSQR(qname="app.example.")
    query = IP(src=CLIENT, dst=RESOLVER) / UDP(sport=53001, dport=53) / DNS(id=71, qd=question)
    reply = (
        IP(src=RESOLVER, dst=CLIENT)
        / UDP(sport=53, dport=53001)
        / DNS(
            id=71,
            qr=1,
            qd=question,
            an=[
                DNSRR(rrname="app.example.", type="CNAME", ttl=300, rdata="edge.example."),
                DNSRR(rrname="edge.example.", type="A", ttl=45, rdata=SERVICE),
            ],
        )
    )
    tunnel = (
        IP(src="203.0.113.1", dst="203.0.113.2")
        / UDP(sport=49152, dport=4789)
        / VXLAN(vni=711)
        / Ether(src="02:00:00:00:00:0a", dst="02:00:00:00:00:0b")
        / IP(src=CLIENT, dst=SERVICE)
        / TCP(sport=41000, dport=443, flags="S")
    )
    return b64encode(capture_bytes([(0, query), (10, reply), (15, tunnel)])).decode()
