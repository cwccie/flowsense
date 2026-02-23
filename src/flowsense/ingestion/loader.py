"""Unified flow loader supporting multiple formats and file types."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from flowsense.ingestion.ipfix import parse_ipfix
from flowsense.ingestion.netflow_v5 import parse_netflow_v5
from flowsense.ingestion.netflow_v9 import parse_netflow_v9
from flowsense.ingestion.sflow import parse_sflow
from flowsense.schema import FlowRecord

logger = logging.getLogger(__name__)

# Map format names to parser functions
_PARSERS: dict[str, Any] = {
    "netflow_v5": parse_netflow_v5,
    "netflow5": parse_netflow_v5,
    "v5": parse_netflow_v5,
    "netflow_v9": parse_netflow_v9,
    "netflow9": parse_netflow_v9,
    "v9": parse_netflow_v9,
    "sflow": parse_sflow,
    "ipfix": parse_ipfix,
}


def _detect_format(records: list[dict[str, Any]]) -> str:
    """Auto-detect flow format from record field names.

    Heuristic-based detection examining common field patterns.
    """
    if not records:
        return "netflow_v5"

    sample = records[0]
    keys_lower = {str(k).lower() for k in sample}

    if "agent_address" in keys_lower or "sampling_rate" in keys_lower:
        return "sflow"

    if any(
        k in keys_lower
        for k in (
            "octet_delta_count",
            "packet_delta_count",
            "flow_start_milliseconds",
            "source_ipv4_address",
        )
    ):
        return "ipfix"

    if any(
        k in keys_lower
        for k in ("ipv4_src_addr", "l4_src_port", "in_bytes", "first_switched")
    ):
        return "netflow_v9"

    return "netflow_v5"


def load_flows(
    records: list[dict[str, Any]],
    fmt: str | None = None,
) -> list[FlowRecord]:
    """Parse flow records from dicts with optional format override.

    Args:
        records: List of flow record dicts.
        fmt: Flow format name. If None, auto-detects.

    Returns:
        List of normalized FlowRecord instances.

    Raises:
        ValueError: If format is unrecognized.
    """
    if fmt is None:
        fmt = _detect_format(records)

    fmt_lower = fmt.lower().replace("-", "_").replace(" ", "_")
    parser = _PARSERS.get(fmt_lower)
    if parser is None:
        raise ValueError(
            f"Unknown flow format: {fmt!r}. "
            f"Valid formats: {', '.join(sorted(_PARSERS.keys()))}"
        )

    logger.info("Parsing %d records as %s", len(records), fmt_lower)
    return parser(records)


def load_flows_from_file(
    path: str | Path,
    fmt: str | None = None,
) -> list[FlowRecord]:
    """Load and parse flow records from a JSON file.

    The file should contain either a JSON array of records or a JSON
    object with a "flows" or "records" key containing the array.

    Args:
        path: Path to JSON file.
        fmt: Flow format name. If None, auto-detects.

    Returns:
        List of normalized FlowRecord instances.

    Raises:
        FileNotFoundError: If path does not exist.
        json.JSONDecodeError: If file is not valid JSON.
    """
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Flow file not found: {filepath}")

    data = json.loads(filepath.read_text(encoding="utf-8"))

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = data.get("flows", data.get("records", data.get("data", [])))
    else:
        raise ValueError(f"Unexpected JSON root type: {type(data).__name__}")

    return load_flows(records, fmt=fmt)
