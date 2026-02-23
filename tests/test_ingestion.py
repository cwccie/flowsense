"""Tests for flow ingestion parsers."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from flowsense.ingestion import (
    load_flows,
    load_flows_from_file,
    parse_ipfix,
    parse_netflow_v5,
    parse_netflow_v9,
    parse_sflow,
)


def test_parse_netflow_v5_dict() -> None:
    """Parse NetFlow v5 records from dict representation."""
    records = [
        {
            "src_addr": "192.168.1.1",
            "dst_addr": "10.0.0.1",
            "src_port": 45000,
            "dst_port": 80,
            "protocol": 6,
            "bytes": 1500,
            "packets": 10,
            "duration_ms": 100,
            "timestamp": 1000,
        }
    ]
    flows = parse_netflow_v5(records)
    assert len(flows) == 1
    assert flows[0].src_ip == "192.168.1.1"
    assert flows[0].dst_port == 80
    assert flows[0].bytes_total == 1500


def test_parse_netflow_v5_alternate_keys() -> None:
    """Parse NetFlow v5 with alternative field names."""
    records = [
        {
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.2",
            "src_port": 443,
            "dst_port": 50000,
            "proto": 6,
            "octets": 3000,
            "pkts": 20,
            "duration": 200,
            "first_switched": 1000,
        }
    ]
    flows = parse_netflow_v5(records)
    assert len(flows) == 1
    assert flows[0].bytes_total == 3000
    assert flows[0].protocol == 6


def test_parse_netflow_v9() -> None:
    """Parse NetFlow v9 records with named fields."""
    records = [
        {
            "IPV4_SRC_ADDR": "172.16.0.1",
            "IPV4_DST_ADDR": "8.8.8.8",
            "L4_SRC_PORT": 50000,
            "L4_DST_PORT": 53,
            "PROTOCOL": 17,
            "IN_BYTES": 200,
            "IN_PKTS": 2,
            "FIRST_SWITCHED": 1000,
            "LAST_SWITCHED": 1010,
        }
    ]
    flows = parse_netflow_v9(records)
    assert len(flows) == 1
    assert flows[0].src_ip == "172.16.0.1"
    assert flows[0].protocol == 17
    assert flows[0].duration_ms == 10.0


def test_parse_sflow() -> None:
    """Parse sFlow samples with sampling rate scaling."""
    records = [
        {
            "agent_address": "192.168.1.1",
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.2",
            "src_port": 80,
            "dst_port": 45000,
            "protocol": 6,
            "frame_length": 1500,
            "sampling_rate": 512,
            "timestamp": 1000,
        }
    ]
    flows = parse_sflow(records)
    assert len(flows) == 1
    assert flows[0].bytes_total == 1500 * 512
    assert flows[0].src_ip == "10.0.0.1"


def test_parse_sflow_override_rate() -> None:
    """Parse sFlow with overridden sampling rate."""
    records = [
        {
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.2",
            "src_port": 80,
            "dst_port": 45000,
            "protocol": 6,
            "frame_length": 100,
            "sampling_rate": 1024,
            "timestamp": 1000,
        }
    ]
    flows = parse_sflow(records, sampling_rate=256)
    assert flows[0].bytes_total == 100 * 256


def test_parse_ipfix() -> None:
    """Parse IPFIX records with IANA-style field names."""
    records = [
        {
            "sourceIPv4Address": "10.1.1.1",
            "destinationIPv4Address": "10.2.2.2",
            "sourceTransportPort": 443,
            "destinationTransportPort": 50000,
            "protocolIdentifier": 6,
            "octetDeltaCount": 5000,
            "packetDeltaCount": 30,
            "flowDurationMilliseconds": 500,
            "timestamp": 2000,
        }
    ]
    flows = parse_ipfix(records)
    assert len(flows) == 1
    assert flows[0].src_ip == "10.1.1.1"
    assert flows[0].bytes_total == 5000
    assert flows[0].duration_ms == 500.0


def test_load_flows_auto_detect_v5() -> None:
    """Auto-detect NetFlow v5 format."""
    records = [
        {
            "src_addr": "10.0.0.1",
            "dst_addr": "10.0.0.2",
            "src_port": 80,
            "dst_port": 50000,
            "protocol": 6,
            "bytes": 1000,
            "packets": 5,
        }
    ]
    flows = load_flows(records)
    assert len(flows) == 1


def test_load_flows_auto_detect_sflow() -> None:
    """Auto-detect sFlow format by agent_address field."""
    records = [
        {
            "agent_address": "192.168.1.1",
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.2",
            "src_port": 80,
            "dst_port": 50000,
            "protocol": 6,
            "frame_length": 1500,
        }
    ]
    flows = load_flows(records)
    assert len(flows) == 1
    assert flows[0].raw["format"] == "sflow"


def test_load_flows_from_file() -> None:
    """Load flows from a JSON file."""
    records = [
        {
            "src_addr": "10.0.0.1",
            "dst_addr": "10.0.0.2",
            "src_port": 80,
            "dst_port": 50000,
            "protocol": 6,
            "bytes": 1000,
            "packets": 5,
        }
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(records, f)
        f.flush()
        flows = load_flows_from_file(f.name)
    assert len(flows) == 1
    Path(f.name).unlink()


def test_load_flows_from_file_with_wrapper() -> None:
    """Load flows from a JSON file with a wrapper object."""
    data = {
        "flows": [
            {
                "src_addr": "10.0.0.1",
                "dst_addr": "10.0.0.2",
                "src_port": 80,
                "dst_port": 50000,
                "protocol": 6,
                "bytes": 2000,
                "packets": 10,
            }
        ]
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        f.flush()
        flows = load_flows_from_file(f.name)
    assert len(flows) == 1
    assert flows[0].bytes_total == 2000
    Path(f.name).unlink()


def test_load_flows_unknown_format() -> None:
    """Raise ValueError for unknown format."""
    with pytest.raises(ValueError, match="Unknown flow format"):
        load_flows([], fmt="unknown_format")


def test_load_flows_file_not_found() -> None:
    """Raise FileNotFoundError for missing file."""
    with pytest.raises(FileNotFoundError):
        load_flows_from_file("/nonexistent/path/flows.json")
