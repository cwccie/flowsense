"""Tests for the FlowRecord schema."""

from __future__ import annotations

from flowsense.schema import PROTOCOL_NAMES, FlowRecord


def test_flow_record_creation() -> None:
    """FlowRecord can be created with all required fields."""
    flow = FlowRecord(
        src_ip="10.0.0.1",
        dst_ip="10.0.0.2",
        src_port=443,
        dst_port=50000,
        protocol=6,
        bytes_total=1500,
        packets=10,
        duration_ms=100.0,
        timestamp=1000.0,
    )
    assert flow.src_ip == "10.0.0.1"
    assert flow.dst_ip == "10.0.0.2"
    assert flow.protocol == 6
    assert flow.bytes_total == 1500


def test_flow_record_key() -> None:
    """FlowRecord.key returns the 5-tuple."""
    flow = FlowRecord(
        src_ip="10.0.0.1",
        dst_ip="10.0.0.2",
        src_port=443,
        dst_port=50000,
        protocol=6,
        bytes_total=1500,
        packets=10,
        duration_ms=100.0,
        timestamp=1000.0,
    )
    assert flow.key() == ("10.0.0.1", "10.0.0.2", 443, 50000, 6)


def test_flow_record_reverse_key() -> None:
    """FlowRecord.reverse_key returns the reversed 5-tuple."""
    flow = FlowRecord(
        src_ip="10.0.0.1",
        dst_ip="10.0.0.2",
        src_port=443,
        dst_port=50000,
        protocol=6,
        bytes_total=1500,
        packets=10,
        duration_ms=100.0,
        timestamp=1000.0,
    )
    assert flow.reverse_key() == ("10.0.0.2", "10.0.0.1", 50000, 443, 6)


def test_flow_record_to_dict() -> None:
    """FlowRecord serializes to dict correctly."""
    flow = FlowRecord(
        src_ip="10.0.0.1",
        dst_ip="10.0.0.2",
        src_port=80,
        dst_port=50000,
        protocol=6,
        bytes_total=500,
        packets=5,
        duration_ms=10.0,
        timestamp=2000.0,
    )
    d = flow.to_dict()
    assert d["src_ip"] == "10.0.0.1"
    assert d["bytes_total"] == 500
    assert isinstance(d["raw"], dict)


def test_flow_record_from_dict() -> None:
    """FlowRecord deserializes from dict correctly."""
    data = {
        "src_ip": "10.0.0.1",
        "dst_ip": "10.0.0.2",
        "src_port": 80,
        "dst_port": 50000,
        "protocol": 6,
        "bytes_total": 500,
        "packets": 5,
        "duration_ms": 10.0,
        "timestamp": 2000.0,
        "extra_field": "ignored",
    }
    flow = FlowRecord.from_dict(data)
    assert flow.src_ip == "10.0.0.1"
    assert flow.protocol == 6


def test_protocol_names() -> None:
    """Protocol name mapping contains standard protocols."""
    assert PROTOCOL_NAMES[6] == "TCP"
    assert PROTOCOL_NAMES[17] == "UDP"
    assert PROTOCOL_NAMES[1] == "ICMP"
