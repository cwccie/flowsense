"""IPFIX (IP Flow Information Export) record parser.

IPFIX is the IETF standard evolution of NetFlow v9, using similar
template-based encoding but with additional Information Elements.
This parser handles JSON/dict representations from IPFIX collectors.
"""

from __future__ import annotations

import re
from typing import Any

from flowsense.schema import FlowRecord

# IANA IPFIX Information Element IDs
_IE_MAP: dict[int, str] = {
    1: "bytes_total",
    2: "packets",
    4: "protocol",
    7: "src_port",
    8: "src_ip",
    11: "dst_port",
    12: "dst_ip",
    27: "src_ip6",
    28: "dst_ip6",
    150: "flow_start_seconds",
    151: "flow_end_seconds",
    152: "flow_start_milliseconds",
    153: "flow_end_milliseconds",
    154: "flow_start_microseconds",
    155: "flow_end_microseconds",
    156: "flow_start_nanoseconds",
    157: "flow_end_nanoseconds",
    161: "flow_duration_milliseconds",
    162: "flow_duration_microseconds",
    176: "icmp_type_ipv4",
    177: "icmp_code_ipv4",
    225: "post_nat_src_ip",
    226: "post_nat_dst_ip",
    227: "post_napt_src_port",
    228: "post_napt_dst_port",
}


def _camel_to_snake(name: str) -> str:
    """Convert camelCase to snake_case."""
    s1 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return s2.lower().replace("-", "_").replace(" ", "_")


def _normalize_ipfix_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Map IPFIX Information Element IDs or names to normalized keys."""
    normalized: dict[str, Any] = {}

    for key, value in rec.items():
        if isinstance(key, int) and key in _IE_MAP:
            normalized[_IE_MAP[key]] = value
            continue

        if not isinstance(key, str):
            continue

        lower = _camel_to_snake(key)

        if lower in (
                "octet_delta_count",
                "octetdeltacount",
                "octet_total_count",
                "octettotalcount",
                "in_bytes",
                "bytes",
                "bytes_total",
            ):
            normalized["bytes_total"] = value
        elif lower in (
                "packet_delta_count",
                "packetdeltacount",
                "packet_total_count",
                "packettotalcount",
                "in_pkts",
                "packets",
            ):
            normalized["packets"] = value
        elif lower in (
                "protocol_identifier",
                "protocolidentifier",
                "protocol",
                "proto",
            ):
            normalized["protocol"] = value
        elif lower in (
                "source_transport_port",
                "sourcetransportport",
                "src_port",
                "l4_src_port",
            ):
            normalized["src_port"] = value
        elif lower in (
                "destination_transport_port",
                "destinationtransportport",
                "dst_port",
                "l4_dst_port",
            ):
            normalized["dst_port"] = value
        elif lower in (
                "source_ipv4_address",
                "source_i_pv4_address",
                "sourceipv4address",
                "src_ip",
                "src_addr",
            ):
            normalized["src_ip"] = value
        elif lower in (
                "destination_ipv4_address",
                "destination_i_pv4_address",
                "destinationipv4address",
                "dst_ip",
                "dst_addr",
            ):
            normalized["dst_ip"] = value
        elif lower in ("flow_start_milliseconds", "flow_start_seconds"):
            normalized["flow_start"] = value
        elif lower in ("flow_end_milliseconds", "flow_end_seconds"):
            normalized["flow_end"] = value
        elif lower in (
                "flow_duration_milliseconds",
                "flowdurationmilliseconds",
                "duration_ms",
                "duration",
            ):
            normalized["duration_ms"] = value
        elif lower == "timestamp":
            normalized["timestamp"] = value
        else:
            normalized[lower] = value

    return normalized


def parse_ipfix(records: list[dict[str, Any]]) -> list[FlowRecord]:
    """Parse IPFIX records from JSON/dict representation.

    Handles both IANA IE-ID keyed records and named-field records
    from collectors like pmacct, GoFlow2, or Logstash.

    Args:
        records: List of dicts with IPFIX fields.

    Returns:
        List of normalized FlowRecord instances.
    """
    flows: list[FlowRecord] = []

    for rec in records:
        norm = _normalize_ipfix_record(rec)

        src_ip = str(norm.get("src_ip", "0.0.0.0"))
        dst_ip = str(norm.get("dst_ip", "0.0.0.0"))
        src_port = int(norm.get("src_port", 0))
        dst_port = int(norm.get("dst_port", 0))
        protocol = int(norm.get("protocol", 0))
        bytes_total = int(norm.get("bytes_total", 0))
        packets = int(norm.get("packets", 0))

        duration_ms = float(norm.get("duration_ms", 0))
        if duration_ms == 0 and "flow_start" in norm and "flow_end" in norm:
            duration_ms = float(norm["flow_end"]) - float(norm["flow_start"])
            if duration_ms < 0:
                duration_ms = 0.0

        timestamp = float(norm.get("timestamp", norm.get("flow_start", 0)))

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
                raw={"format": "ipfix", **rec},
            )
        )

    return flows
