"""sFlow record parser.

sFlow uses packet sampling rather than flow-level export. Each sample
contains a sampled packet header plus counters. This parser normalizes
sFlow samples to the FlowRecord schema, scaling byte/packet counts
by the sampling rate to approximate true volumes.
"""

from __future__ import annotations

from typing import Any

from flowsense.schema import FlowRecord

# Default sFlow sampling rate (1-in-N)
DEFAULT_SAMPLING_RATE = 1024


def _extract_ip_info(sample: dict[str, Any]) -> tuple[str, str, int, int, int]:
    """Extract IP 5-tuple from an sFlow sample dict."""
    src_ip = str(sample.get("src_ip", sample.get("agent_address", "0.0.0.0")))
    dst_ip = str(sample.get("dst_ip", sample.get("dst_address", "0.0.0.0")))
    src_port = int(sample.get("src_port", 0))
    dst_port = int(sample.get("dst_port", 0))
    protocol = int(sample.get("protocol", sample.get("ip_protocol", 0)))
    return src_ip, dst_ip, src_port, dst_port, protocol


def parse_sflow(
    records: list[dict[str, Any]],
    sampling_rate: int | None = None,
) -> list[FlowRecord]:
    """Parse sFlow sample records from JSON/dict representation.

    Args:
        records: List of dicts with sFlow sample fields. Expected keys
            include agent_address, src_ip/dst_ip, frame_length, etc.
        sampling_rate: Override sampling rate. If None, uses the rate
            from each record or falls back to DEFAULT_SAMPLING_RATE.

    Returns:
        List of normalized FlowRecord instances with byte/packet
        counts scaled by sampling rate.
    """
    flows: list[FlowRecord] = []

    for rec in records:
        rate = sampling_rate or int(
            rec.get("sampling_rate", rec.get("sample_rate", DEFAULT_SAMPLING_RATE))
        )

        src_ip, dst_ip, src_port, dst_port, protocol = _extract_ip_info(rec)

        raw_bytes = int(rec.get("frame_length", rec.get("bytes", rec.get("octets", 0))))
        raw_packets = int(rec.get("sample_count", rec.get("packets", 1)))

        bytes_total = raw_bytes * rate
        packets = raw_packets * rate

        duration_ms = float(rec.get("duration_ms", rec.get("duration", 0)))
        timestamp = float(rec.get("timestamp", rec.get("capture_time", 0)))

        flows.append(
            FlowRecord(
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                protocol=protocol,
                bytes_total=bytes_total,
                packets=packets,
                duration_ms=duration_ms,
                timestamp=timestamp,
                raw={
                    "format": "sflow",
                    "sampling_rate": rate,
                    **rec,
                },
            )
        )

    return flows
