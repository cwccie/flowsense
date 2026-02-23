"""Tests for temporal analysis."""

from __future__ import annotations

from flowsense.schema import FlowRecord
from flowsense.temporal import TemporalAnalyzer, create_windows


def test_create_windows(temporal_flows: list[FlowRecord]) -> None:
    """Time windows are created correctly from flows."""
    windows = create_windows(temporal_flows, window_seconds=300.0)
    assert len(windows) >= 2
    for w in windows:
        assert w.flow_count > 0
        assert w.graph.num_nodes > 0


def test_create_windows_empty() -> None:
    """Empty flow list produces no windows."""
    windows = create_windows([], window_seconds=300.0)
    assert len(windows) == 0


def test_create_windows_single_flow() -> None:
    """Single flow produces one window."""
    flows = [
        FlowRecord(
            src_ip="10.0.0.1",
            dst_ip="10.0.0.2",
            src_port=80,
            dst_port=50000,
            protocol=6,
            bytes_total=1000,
            packets=5,
            duration_ms=50.0,
            timestamp=100.0,
        )
    ]
    windows = create_windows(flows, window_seconds=300.0)
    assert len(windows) == 1
    assert windows[0].flow_count == 1


def test_window_properties() -> None:
    """TimeWindow properties compute correctly."""
    flows = [
        FlowRecord(
            src_ip="10.0.0.1",
            dst_ip="10.0.0.2",
            src_port=80,
            dst_port=50000,
            protocol=6,
            bytes_total=1000,
            packets=5,
            duration_ms=50.0,
            timestamp=100.0,
        )
    ]
    windows = create_windows(flows, window_seconds=300.0)
    w = windows[0]
    assert w.duration_seconds == 300.0


def test_detect_topology_changes(temporal_flows: list[FlowRecord]) -> None:
    """Topology changes are detected between windows."""
    windows = create_windows(temporal_flows, window_seconds=300.0)
    analyzer = TemporalAnalyzer()
    changes = analyzer.detect_topology_changes(windows)
    # There should be at least one change (different IPs in different windows)
    assert len(changes) >= 1
    for c in changes:
        assert 0 <= c.change_score <= 1.0


def test_detect_topology_changes_single_window() -> None:
    """No topology changes with only one window."""
    flows = [
        FlowRecord(
            src_ip="10.0.0.1",
            dst_ip="10.0.0.2",
            src_port=80,
            dst_port=50000,
            protocol=6,
            bytes_total=1000,
            packets=5,
            duration_ms=50.0,
            timestamp=100.0,
        )
    ]
    windows = create_windows(flows, window_seconds=300.0)
    analyzer = TemporalAnalyzer()
    changes = analyzer.detect_topology_changes(windows)
    assert len(changes) == 0


def test_detect_volume_anomalies(temporal_flows: list[FlowRecord]) -> None:
    """Volume anomalies detection runs without errors."""
    windows = create_windows(temporal_flows, window_seconds=300.0)
    analyzer = TemporalAnalyzer(volume_threshold=2.0, baseline_windows=1)
    anomalies = analyzer.detect_volume_anomalies(windows)
    # Result type is correct regardless of count
    assert isinstance(anomalies, list)
