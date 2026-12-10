"""Check passive classic pcap parsing and the busiest-interface workflow."""

import struct
from decimal import Decimal
from io import BytesIO

import pytest

from examples.packet_capture import _demo_pcap, _execute, summarize_pcap


@pytest.mark.anyio
async def test_packet_capture_tree_ranks_addresses_for_the_busiest_interface(http_mcp_url):
    summaries = [
        {"interface": "quiet", "capture_id": "trial", **summarize_pcap(_demo_pcap("192.0.2.2"))},
        {
            "interface": "busy",
            "capture_id": "trial",
            **summarize_pcap(
                _demo_pcap("192.0.2.1", "192.0.2.1", "192.0.2.2", "192.0.2.2"),
                end=Decimal("4"),
            ),
        },
    ]
    assert await _execute(http_mcp_url, summaries, capture_id="trial", top=2) == {
        "capture_id": "trial",
        "interface": "busy",
        "packets": 3,
        "ip_ranking": [
            {"address": "203.0.113.5", "packets": 3},
            {"address": "192.0.2.1", "packets": 2},
        ],
    }


def test_pcap_supports_nanosecond_windows_and_counts_non_ip_frames():
    capture = BytesIO()
    capture.write(struct.pack(">IHHIIII", 0xA1B23C4D, 2, 4, 0, 0, 65535, 1))
    frame = bytes(12) + bytes.fromhex("0806") + bytes(28)
    capture.write(struct.pack(">IIII", 10, 1, len(frame), len(frame)))
    capture.write(frame)
    capture.seek(0)
    assert summarize_pcap(capture, start=Decimal("10.000000001"), end=Decimal("10.000000002")) == {
        "packets": 1,
        "addresses": [],
    }


def test_truncated_packet_capture_is_rejected():
    truncated = BytesIO(_demo_pcap("192.0.2.1").getvalue()[:-1])
    with pytest.raises(ValueError, match="Truncated pcap"):
        summarize_pcap(truncated)
