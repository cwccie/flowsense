"""NetFlow v5 record parser.

NetFlow v5 is a fixed-format export with 48-byte flow records.
This parser handles both raw binary packets and JSON/dict
representations commonly produced by flow collectors.
"""

from __future__ import annotations

import struct
from typing import Any

from flowsense.schema import FlowRecord

# NetFlow v5 header: 24 bytes
_V5_HEADER_FMT = "!HHIIIIBBH"
_V5_HEADER_SIZE = struct.calcsize(_V5_HEADER_FMT)

# NetFlow v5 record: 48 bytes
_V5_RECORD_FMT = "!IIIHHIIIIHHBBBBHHBBH"
_V5_RECORD_SIZE = struct.calcsize(_V5_RECORD_FMT)


def _ip_from_int(val: int) -> str:
    """Convert a 32-bit integer to dotted-quad IP string."""
    return f"{(val >> 24) & 0xFF}.{(val >> 16) & 0xFF}.{(val >> 8) & 0xFF}.{val & 0xFF}"


def parse_netflow_v5_binary(data: bytes) -> list[FlowRecord]:
    """Parse raw NetFlow v5 binary packet.

    Args:
        data: Raw bytes of a NetFlow v5 export packet.

    Returns:
        List of normalized FlowRecord instances.

    Raises:
        ValueError: If the packet is too short or has wrong version.
    """
    if len(data) < _V5_HEADER_SIZE:
        raise ValueError(f"Packet too short for v5 header: {len(data)} bytes")

    header = struct.unpack(_V5_HEADER_FMT, data[:_V5_HEADER_SIZE])
    version = header[0]
    count = header[1]
    sys_uptime_ms = header[2]
    unix_secs = header[3]
    unix_nsecs = header[4]

    if version != 5:
        raise ValueError(f"Expected NetFlow v5, got version {version}")

    expected_size = _V5_HEADER_SIZE + count * _V5_RECORD_SIZE
    if len(data) < expected_size:
        raise ValueError(
            f"Packet too short: expected {expected_size} bytes, got {len(data)}"
        )

    base_ts = unix_secs + unix_nsecs / 1e9
    records: list[FlowRecord] = []

    for i in range(count):
        offset = _V5_HEADER_SIZE + i * _V5_RECORD_SIZE
        rec = struct.unpack(_V5_RECORD_FMT, data[offset : offset + _V5_RECORD_SIZE])

        src_ip = _ip_from_int(rec[0])
        dst_ip = _ip_from_int(rec[1])
        packets = rec[4]
        bytes_total = rec[5]
        first_ms = rec[6]
        last_ms = rec[7]
        src_port = rec[8]
        dst_port = rec[9]
        protocol = rec[12]

        duration_ms = float(last_ms - first_ms) if last_ms >= first_ms else 0.0
        flow_start_offset = first_ms / 1000.0
        timestamp = base_ts - (sys_uptime_ms / 1000.0) + flow_start_offset

        records.append(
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
                raw={"format": "netflow_v5", "record_index": i},
            )
        )

    return records


def parse_netflow_v5(records: list[dict[str, Any]]) -> list[FlowRecord]:
    """Parse NetFlow v5 records from JSON/dict representation.

    Args:
        records: List of dicts with NetFlow v5 fields. Expected keys
            include src_addr/dst_addr (or src_ip/dst_ip), src_port,
            dst_port, protocol, bytes/octets, packets, duration.

    Returns:
        List of normalized FlowRecord instances.
    """
    flows: list[FlowRecord] = []
    for rec in records:
        src_ip = str(rec.get("src_addr", rec.get("src_ip", "0.0.0.0")))
        dst_ip = str(rec.get("dst_addr", rec.get("dst_ip", "0.0.0.0")))
        src_port = int(rec.get("src_port", 0))
        dst_port = int(rec.get("dst_port", 0))
        protocol = int(rec.get("protocol", rec.get("proto", 0)))
        bytes_total = int(rec.get("bytes", rec.get("octets", rec.get("bytes_total", 0))))
        packets = int(rec.get("packets", rec.get("pkts", 0)))
        duration_ms = float(rec.get("duration_ms", rec.get("duration", 0)))
        timestamp = float(rec.get("timestamp", rec.get("first_switched", 0)))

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
                raw={"format": "netflow_v5", **rec},
            )
        )

    return flows
