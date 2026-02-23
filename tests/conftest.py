"""Shared test fixtures for FlowSense test suite."""

from __future__ import annotations

import pytest

from flowsense.schema import FlowRecord


@pytest.fixture
def sample_flows() -> list[FlowRecord]:
    """Generate a set of sample flow records for testing."""
    return [
        FlowRecord(
            src_ip="192.168.1.10",
            dst_ip="10.0.0.1",
            src_port=45000,
            dst_port=80,
            protocol=6,
            bytes_total=1500,
            packets=10,
            duration_ms=100.0,
            timestamp=1000.0,
        ),
        FlowRecord(
            src_ip="192.168.1.10",
            dst_ip="10.0.0.2",
            src_port=45001,
            dst_port=443,
            protocol=6,
            bytes_total=3000,
            packets=20,
            duration_ms=200.0,
            timestamp=1001.0,
        ),
        FlowRecord(
            src_ip="10.0.0.1",
            dst_ip="192.168.1.10",
            src_port=80,
            dst_port=45000,
            protocol=6,
            bytes_total=50000,
            packets=40,
            duration_ms=100.0,
            timestamp=1000.5,
        ),
        FlowRecord(
            src_ip="192.168.1.20",
            dst_ip="10.0.0.1",
            src_port=50000,
            dst_port=22,
            protocol=6,
            bytes_total=500,
            packets=5,
            duration_ms=50.0,
            timestamp=1002.0,
        ),
        FlowRecord(
            src_ip="172.16.0.5",
            dst_ip="10.0.0.3",
            src_port=60000,
            dst_port=53,
            protocol=17,
            bytes_total=200,
            packets=2,
            duration_ms=10.0,
            timestamp=1003.0,
        ),
    ]


@pytest.fixture
def ddos_flows() -> list[FlowRecord]:
    """Generate flows simulating a DDoS attack with high fan-in."""
    target = "10.0.0.100"
    flows = []
    for i in range(100):
        flows.append(
            FlowRecord(
                src_ip=f"203.0.113.{i % 256}",
                dst_ip=target,
                src_port=10000 + i,
                dst_port=80,
                protocol=6,
                bytes_total=50000,
                packets=100,
                duration_ms=5.0,
                timestamp=1000.0 + i * 0.01,
            )
        )
    return flows


@pytest.fixture
def port_scan_flows() -> list[FlowRecord]:
    """Generate flows simulating a port scan."""
    scanner = "192.168.1.99"
    target = "10.0.0.50"
    flows = []
    for port in range(1, 101):
        flows.append(
            FlowRecord(
                src_ip=scanner,
                dst_ip=target,
                src_port=40000 + port,
                dst_port=port,
                protocol=6,
                bytes_total=60,
                packets=1,
                duration_ms=1.0,
                timestamp=1000.0 + port * 0.1,
            )
        )
    return flows


@pytest.fixture
def lateral_movement_flows() -> list[FlowRecord]:
    """Generate flows simulating lateral movement between internal hosts."""
    flows = []
    compromised = "192.168.1.50"
    for i in range(10):
        flows.append(
            FlowRecord(
                src_ip=compromised,
                dst_ip=f"192.168.1.{100 + i}",
                src_port=50000 + i,
                dst_port=445,
                protocol=6,
                bytes_total=2000,
                packets=15,
                duration_ms=300.0,
                timestamp=1000.0 + i,
            )
        )
    return flows


@pytest.fixture
def exfiltration_flows() -> list[FlowRecord]:
    """Generate flows simulating data exfiltration."""
    internal = "192.168.1.200"
    external = "93.184.216.34"
    flows = []
    # Large outbound
    for i in range(20):
        flows.append(
            FlowRecord(
                src_ip=internal,
                dst_ip=external,
                src_port=50000 + i,
                dst_port=443,
                protocol=6,
                bytes_total=5_000_000,
                packets=3000,
                duration_ms=10000.0,
                timestamp=1000.0 + i * 10,
            )
        )
    # Small inbound
    flows.append(
        FlowRecord(
            src_ip=external,
            dst_ip=internal,
            src_port=443,
            dst_port=50000,
            protocol=6,
            bytes_total=1000,
            packets=5,
            duration_ms=50.0,
            timestamp=1000.0,
        )
    )
    return flows


@pytest.fixture
def temporal_flows() -> list[FlowRecord]:
    """Generate flows spanning multiple time windows."""
    flows = []
    # Window 1: 0-300s (normal)
    for i in range(10):
        flows.append(
            FlowRecord(
                src_ip="192.168.1.10",
                dst_ip="10.0.0.1",
                src_port=45000 + i,
                dst_port=80,
                protocol=6,
                bytes_total=1000,
                packets=5,
                duration_ms=50.0,
                timestamp=float(i * 20),
            )
        )
    # Window 2: 300-600s (normal, different topology)
    for i in range(10):
        flows.append(
            FlowRecord(
                src_ip="192.168.1.20",
                dst_ip="10.0.0.2",
                src_port=46000 + i,
                dst_port=443,
                protocol=6,
                bytes_total=1500,
                packets=8,
                duration_ms=80.0,
                timestamp=300.0 + float(i * 20),
            )
        )
    # Window 3: 600-900s (anomalous volume spike)
    for i in range(10):
        flows.append(
            FlowRecord(
                src_ip="192.168.1.10",
                dst_ip="10.0.0.1",
                src_port=47000 + i,
                dst_port=80,
                protocol=6,
                bytes_total=500000,
                packets=500,
                duration_ms=50.0,
                timestamp=600.0 + float(i * 20),
            )
        )
    return flows
