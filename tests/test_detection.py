"""Tests for attack pattern detection."""

from __future__ import annotations

from flowsense.detection import (
    AttackPattern,
    detect_all,
    detect_ddos,
    detect_exfiltration,
    detect_lateral_movement,
    detect_port_scan,
)
from flowsense.graph import build_graph
from flowsense.schema import FlowRecord


def test_detect_ddos(ddos_flows: list[FlowRecord]) -> None:
    """DDoS detection finds high fan-in targets."""
    graph = build_graph(ddos_flows)
    results = detect_ddos(graph, fan_in_threshold=10, volume_threshold=100_000)
    assert len(results) >= 1
    assert results[0].pattern == AttackPattern.DDOS
    assert "10.0.0.100" in results[0].target_ips
    assert results[0].confidence > 0


def test_detect_port_scan(port_scan_flows: list[FlowRecord]) -> None:
    """Port scan detection finds high port diversity scanners."""
    graph = build_graph(port_scan_flows)
    results = detect_port_scan(
        graph, port_scan_flows, port_threshold=20, fan_out_threshold=5
    )
    assert len(results) >= 1
    assert results[0].pattern == AttackPattern.PORT_SCAN
    assert "192.168.1.99" in results[0].source_ips
    assert results[0].evidence["unique_ports"] >= 20


def test_detect_lateral_movement(lateral_movement_flows: list[FlowRecord]) -> None:
    """Lateral movement detection finds new internal connections."""
    graph = build_graph(lateral_movement_flows)
    results = detect_lateral_movement(graph, lateral_movement_flows)
    assert len(results) >= 1
    assert results[0].pattern == AttackPattern.LATERAL_MOVEMENT
    assert "192.168.1.50" in results[0].source_ips


def test_detect_lateral_movement_with_baseline(
    lateral_movement_flows: list[FlowRecord],
) -> None:
    """Lateral movement respects baseline edges."""
    graph = build_graph(lateral_movement_flows)
    # If all edges are in baseline, nothing should be detected
    baseline = {
        (f.src_ip, f.dst_ip)
        for f in lateral_movement_flows
    }
    results = detect_lateral_movement(graph, lateral_movement_flows, baseline_edges=baseline)
    assert len(results) == 0


def test_detect_exfiltration(exfiltration_flows: list[FlowRecord]) -> None:
    """Exfiltration detection finds high outbound volume."""
    graph = build_graph(exfiltration_flows)
    results = detect_exfiltration(
        graph,
        exfiltration_flows,
        volume_threshold=1_000_000,
        ratio_threshold=2.0,
    )
    assert len(results) >= 1
    assert results[0].pattern == AttackPattern.EXFILTRATION
    assert "192.168.1.200" in results[0].source_ips


def test_detect_all(sample_flows: list[FlowRecord]) -> None:
    """detect_all runs all detectors without error."""
    graph = build_graph(sample_flows)
    results = detect_all(graph, sample_flows)
    assert isinstance(results, list)
    # Results should be sorted by confidence
    for i in range(1, len(results)):
        assert results[i].confidence <= results[i - 1].confidence


def test_detect_all_empty() -> None:
    """detect_all handles empty graph."""
    graph = build_graph([])
    results = detect_all(graph, [])
    assert results == []


def test_detection_result_fields(ddos_flows: list[FlowRecord]) -> None:
    """DetectionResult has all expected fields."""
    graph = build_graph(ddos_flows)
    results = detect_ddos(graph, fan_in_threshold=10, volume_threshold=100_000)
    if results:
        r = results[0]
        assert r.pattern in AttackPattern
        assert 0 <= r.confidence <= 1.0
        assert isinstance(r.source_ips, list)
        assert isinstance(r.target_ips, list)
        assert isinstance(r.evidence, dict)
        assert isinstance(r.description, str)
