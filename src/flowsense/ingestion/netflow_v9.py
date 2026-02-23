"""NetFlow v9 record parser.

NetFlow v9 uses template-based encoding with variable field sets.
This parser handles JSON/dict representations with template-defined
fields, normalizing them to the common FlowRecord schema.
"""

from __future__ import annotations

from typing import Any

from flowsense.schema import FlowRecord

# NetFlow v9 Information Element IDs to field names
_FIELD_MAP: dict[int, str] = {
    1: "bytes_total",
    2: "packets",
    4: "protocol",
    7: "src_port",
    8: "src_ip",
    10: "src_port",
    11: "dst_port",
    12: "dst_ip",
    21: "last_switched",
    22: "first_switched",
    27: "src_ip6",
    28: "dst_ip6",
    152: "timestamp",
    153: "duration_ms",
}


def _normalize_v9_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Map NetFlow v9 field IDs or names to normalized keys."""
    normalized: dict[str, Any] = {}

    for key, value in rec.items():
        if isinstance(key, int) and key in _FIELD_MAP:
            normalized[_FIELD_MAP[key]] = value
        elif isinstance(key, str):
            lower_key = key.lower().replace("-", "_").replace(" ", "_")
            if lower_key in (
                "in_bytes",
                "in_octets",
                "octets",
                "bytes",
                "bytes_total",
            ):
                normalized["bytes_total"] = value
            elif lower_key in ("in_pkts", "packets", "pkts"):
                normalized["packets"] = value
            elif lower_key in ("protocol", "proto"):
                normalized["protocol"] = value
            elif lower_key in ("l4_src_port", "src_port", "source_port"):
                normalized["src_port"] = value
            elif lower_key in ("l4_dst_port", "dst_port", "destination_port"):
                normalized["dst_port"] = value
            elif lower_key in (
                "ipv4_src_addr",
                "src_addr",
                "src_ip",
                "source_address",
            ):
                normalized["src_ip"] = value
            elif lower_key in (
                "ipv4_dst_addr",
                "dst_addr",
                "dst_ip",
                "destination_address",
            ):
                normalized["dst_ip"] = value
            elif lower_key in ("first_switched", "flow_start_milliseconds"):
                normalized["first_switched"] = value
            elif lower_key in ("last_switched", "flow_end_milliseconds"):
                normalized["last_switched"] = value
            elif lower_key in ("timestamp", "flow_start_seconds"):
                normalized["timestamp"] = value
            elif lower_key in ("duration", "duration_ms"):
                normalized["duration_ms"] = value
            else:
                normalized[lower_key] = value

    return normalized


def parse_netflow_v9(records: list[dict[str, Any]]) -> list[FlowRecord]:
    """Parse NetFlow v9 records from JSON/dict representation.

    Handles both raw field-ID keyed records and named-field records
    from collectors like nfdump, GoFlow, or pmacct.

    Args:
        records: List of dicts with NetFlow v9 fields.

    Returns:
        List of normalized FlowRecord instances.
    """
    flows: list[FlowRecord] = []

    for rec in records:
        norm = _normalize_v9_record(rec)

        src_ip = str(norm.get("src_ip", "0.0.0.0"))
        dst_ip = str(norm.get("dst_ip", "0.0.0.0"))
        src_port = int(norm.get("src_port", 0))
        dst_port = int(norm.get("dst_port", 0))
        protocol = int(norm.get("protocol", 0))
        bytes_total = int(norm.get("bytes_total", 0))
        packets = int(norm.get("packets", 0))

        duration_ms = float(norm.get("duration_ms", 0))
        if duration_ms == 0 and "first_switched" in norm and "last_switched" in norm:
            duration_ms = float(norm["last_switched"]) - float(norm["first_switched"])
            if duration_ms < 0:
                duration_ms = 0.0

        timestamp = float(norm.get("timestamp", norm.get("first_switched", 0)))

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
                raw={"format": "netflow_v9", **rec},
            )
        )

    return flows
