"""Tests for dashboard export."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from flowsense.dashboard import generate_alert_rules, generate_dashboard, generate_flow_statistics
from flowsense.dashboard.export import export_dashboard
from flowsense.detection import detect_all
from flowsense.graph import build_graph
from flowsense.schema import FlowRecord


def test_generate_flow_statistics(sample_flows: list[FlowRecord]) -> None:
    """Flow statistics contain expected keys."""
    graph = build_graph(sample_flows)
    stats = generate_flow_statistics(sample_flows, graph)
    assert stats["total_flows"] == len(sample_flows)
    assert stats["total_bytes"] > 0
    assert stats["unique_sources"] > 0
    assert "protocols" in stats
    assert "top_talkers" in stats


def test_generate_flow_statistics_empty() -> None:
    """Flow statistics handle empty input."""
    graph = build_graph([])
    stats = generate_flow_statistics([], graph)
    assert stats["total_flows"] == 0
    assert stats["total_bytes"] == 0


def test_generate_dashboard(sample_flows: list[FlowRecord]) -> None:
    """Dashboard JSON has valid Grafana structure."""
    graph = build_graph(sample_flows)
    stats = generate_flow_statistics(sample_flows, graph)
    detections = detect_all(graph, sample_flows)
    dash = generate_dashboard(stats, detections)
    assert "dashboard" in dash
    assert dash["dashboard"]["uid"] == "flowsense-main"
    assert len(dash["dashboard"]["panels"]) > 0
    # Verify it serializes to valid JSON
    json_str = json.dumps(dash)
    assert len(json_str) > 0


def test_generate_alert_rules(ddos_flows: list[FlowRecord]) -> None:
    """Alert rules are generated for high-confidence detections."""
    from flowsense.detection import detect_ddos

    graph = build_graph(ddos_flows)
    detections = detect_ddos(graph, fan_in_threshold=10, volume_threshold=100_000)
    rules = generate_alert_rules(detections, min_confidence=0.1)
    assert len(rules) >= 1
    for rule in rules:
        assert "uid" in rule
        assert "title" in rule
        assert rule["labels"]["source"] == "flowsense"


def test_export_dashboard_to_file(sample_flows: list[FlowRecord]) -> None:
    """Dashboard exports to JSON file."""
    graph = build_graph(sample_flows)
    stats = generate_flow_statistics(sample_flows, graph)
    detections = detect_all(graph, sample_flows)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = export_dashboard(f.name, stats, detections)
        assert path.exists()
        data = json.loads(path.read_text())
        assert "dashboard" in data
        Path(f.name).unlink()
