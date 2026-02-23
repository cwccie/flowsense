"""Grafana-compatible dashboard and alert rule generation.

Generates JSON dashboard definitions and alert rules from
FlowSense detection results and flow statistics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flowsense.detection.patterns import DetectionResult
from flowsense.graph.builder import FlowGraph
from flowsense.schema import FlowRecord


def generate_flow_statistics(
    flows: list[FlowRecord],
    flow_graph: FlowGraph,
) -> dict[str, Any]:
    """Generate summary statistics from flow data.

    Args:
        flows: List of flow records.
        flow_graph: Built flow graph.

    Returns:
        Dictionary of flow statistics.
    """
    if not flows:
        return {
            "total_flows": 0,
            "total_bytes": 0,
            "total_packets": 0,
            "unique_sources": 0,
            "unique_destinations": 0,
            "unique_pairs": 0,
            "protocols": {},
            "top_talkers": [],
            "top_listeners": [],
        }

    total_bytes = sum(f.bytes_total for f in flows)
    total_packets = sum(f.packets for f in flows)
    sources = set()
    destinations = set()
    pairs = set()
    protocols: dict[int, int] = {}
    src_bytes: dict[str, int] = {}
    dst_bytes: dict[str, int] = {}

    for flow in flows:
        sources.add(flow.src_ip)
        destinations.add(flow.dst_ip)
        pairs.add((flow.src_ip, flow.dst_ip))
        protocols[flow.protocol] = protocols.get(flow.protocol, 0) + 1
        src_bytes[flow.src_ip] = src_bytes.get(flow.src_ip, 0) + flow.bytes_total
        dst_bytes[flow.dst_ip] = dst_bytes.get(flow.dst_ip, 0) + flow.bytes_total

    top_talkers = sorted(src_bytes.items(), key=lambda x: x[1], reverse=True)[:10]
    top_listeners = sorted(dst_bytes.items(), key=lambda x: x[1], reverse=True)[:10]

    return {
        "total_flows": len(flows),
        "total_bytes": total_bytes,
        "total_packets": total_packets,
        "unique_sources": len(sources),
        "unique_destinations": len(destinations),
        "unique_pairs": len(pairs),
        "graph_nodes": flow_graph.num_nodes,
        "graph_edges": flow_graph.num_edges,
        "protocols": {str(k): v for k, v in sorted(protocols.items())},
        "top_talkers": [{"ip": ip, "bytes": b} for ip, b in top_talkers],
        "top_listeners": [{"ip": ip, "bytes": b} for ip, b in top_listeners],
    }


def _panel(
    title: str,
    panel_type: str,
    grid_pos: dict[str, int],
    targets: list[dict[str, Any]],
    panel_id: int,
    **overrides: Any,
) -> dict[str, Any]:
    """Create a Grafana panel definition."""
    panel: dict[str, Any] = {
        "id": panel_id,
        "title": title,
        "type": panel_type,
        "gridPos": grid_pos,
        "targets": targets,
        "datasource": {"type": "prometheus", "uid": "flowsense"},
    }
    panel.update(overrides)
    return panel


def generate_dashboard(
    statistics: dict[str, Any],
    detections: list[DetectionResult],
    title: str = "FlowSense Network Anomaly Detection",
) -> dict[str, Any]:
    """Generate a Grafana-compatible JSON dashboard.

    Args:
        statistics: Flow statistics from generate_flow_statistics.
        detections: List of detection results.
        title: Dashboard title.

    Returns:
        Grafana dashboard JSON structure.
    """
    panels: list[dict[str, Any]] = []
    panel_id = 1

    # Row 1: Overview stats
    panels.append(
        _panel(
            title="Total Flows",
            panel_type="stat",
            grid_pos={"h": 4, "w": 6, "x": 0, "y": 0},
            targets=[],
            panel_id=panel_id,
            fieldConfig={
                "defaults": {"unit": "short"},
                "overrides": [],
            },
            options={"textMode": "value", "colorMode": "background"},
        )
    )
    panel_id += 1

    panels.append(
        _panel(
            title="Total Bytes",
            panel_type="stat",
            grid_pos={"h": 4, "w": 6, "x": 6, "y": 0},
            targets=[],
            panel_id=panel_id,
            fieldConfig={"defaults": {"unit": "bytes"}},
        )
    )
    panel_id += 1

    panels.append(
        _panel(
            title="Unique Sources",
            panel_type="stat",
            grid_pos={"h": 4, "w": 6, "x": 12, "y": 0},
            targets=[],
            panel_id=panel_id,
        )
    )
    panel_id += 1

    panels.append(
        _panel(
            title="Active Detections",
            panel_type="stat",
            grid_pos={"h": 4, "w": 6, "x": 18, "y": 0},
            targets=[],
            panel_id=panel_id,
            options={"colorMode": "background"},
            fieldConfig={
                "defaults": {
                    "thresholds": {
                        "steps": [
                            {"color": "green", "value": None},
                            {"color": "yellow", "value": 1},
                            {"color": "red", "value": 5},
                        ]
                    }
                }
            },
        )
    )
    panel_id += 1

    # Row 2: Flow volume time series
    panels.append(
        _panel(
            title="Flow Volume Over Time",
            panel_type="timeseries",
            grid_pos={"h": 8, "w": 12, "x": 0, "y": 4},
            targets=[
                {
                    "expr": "flowsense_bytes_total",
                    "legendFormat": "Bytes",
                },
                {
                    "expr": "flowsense_packets_total",
                    "legendFormat": "Packets",
                },
            ],
            panel_id=panel_id,
        )
    )
    panel_id += 1

    # Row 2: Protocol distribution
    panels.append(
        _panel(
            title="Protocol Distribution",
            panel_type="piechart",
            grid_pos={"h": 8, "w": 12, "x": 12, "y": 4},
            targets=[{"expr": "flowsense_flows_by_protocol"}],
            panel_id=panel_id,
        )
    )
    panel_id += 1

    # Row 3: Top talkers table
    panels.append(
        _panel(
            title="Top Talkers",
            panel_type="table",
            grid_pos={"h": 8, "w": 12, "x": 0, "y": 12},
            targets=[{"expr": "topk(10, flowsense_src_bytes)"}],
            panel_id=panel_id,
        )
    )
    panel_id += 1

    # Row 3: Detection results table
    detection_rows = []
    for det in detections:
        detection_rows.append({
            "pattern": det.pattern.value,
            "confidence": f"{det.confidence:.2f}",
            "sources": ", ".join(det.source_ips[:5]),
            "targets": ", ".join(det.target_ips[:5]),
            "description": det.description,
        })

    panels.append(
        _panel(
            title="Attack Detections",
            panel_type="table",
            grid_pos={"h": 8, "w": 12, "x": 12, "y": 12},
            targets=[],
            panel_id=panel_id,
            options={
                "showHeader": True,
                "sortBy": [{"displayName": "confidence", "desc": True}],
            },
        )
    )
    panel_id += 1

    # Row 4: Graph topology visualization
    panels.append(
        _panel(
            title="Network Topology Graph",
            panel_type="nodeGraph",
            grid_pos={"h": 10, "w": 24, "x": 0, "y": 20},
            targets=[{"expr": "flowsense_graph_edges"}],
            panel_id=panel_id,
        )
    )

    dashboard: dict[str, Any] = {
        "dashboard": {
            "id": None,
            "uid": "flowsense-main",
            "title": title,
            "tags": ["flowsense", "network", "anomaly-detection", "gnn"],
            "timezone": "browser",
            "schemaVersion": 39,
            "version": 1,
            "refresh": "30s",
            "time": {"from": "now-1h", "to": "now"},
            "panels": panels,
            "annotations": {
                "list": [
                    {
                        "name": "FlowSense Alerts",
                        "datasource": {"type": "prometheus", "uid": "flowsense"},
                        "enable": True,
                        "iconColor": "red",
                    }
                ]
            },
            "templating": {"list": []},
        },
        "overwrite": True,
        "meta": {
            "generator": "flowsense",
            "statistics": statistics,
            "detection_count": len(detections),
            "detection_summary": detection_rows,
        },
    }

    return dashboard


def generate_alert_rules(
    detections: list[DetectionResult],
    min_confidence: float = 0.5,
) -> list[dict[str, Any]]:
    """Generate Grafana alert rules from detection results.

    Args:
        detections: List of detection results.
        min_confidence: Minimum confidence to generate an alert.

    Returns:
        List of Grafana alert rule definitions.
    """
    rules: list[dict[str, Any]] = []

    for i, det in enumerate(detections):
        if det.confidence < min_confidence:
            continue

        severity = "critical" if det.confidence >= 0.8 else "warning"

        rule: dict[str, Any] = {
            "uid": f"flowsense-alert-{i}",
            "title": f"FlowSense: {det.pattern.value} detected",
            "condition": "threshold",
            "data": [
                {
                    "refId": "A",
                    "queryType": "instant",
                    "model": {
                        "expr": f"flowsense_detection_{det.pattern.value}_confidence",
                    },
                }
            ],
            "noDataState": "OK",
            "execErrState": "Alerting",
            "for": "1m",
            "labels": {
                "severity": severity,
                "pattern": det.pattern.value,
                "source": "flowsense",
            },
            "annotations": {
                "summary": det.description,
                "confidence": f"{det.confidence:.2f}",
                "sources": ", ".join(det.source_ips[:5]),
                "targets": ", ".join(det.target_ips[:5]),
            },
        }
        rules.append(rule)

    return rules


def export_dashboard(
    output_path: str | Path,
    statistics: dict[str, Any],
    detections: list[DetectionResult],
    title: str = "FlowSense Network Anomaly Detection",
) -> Path:
    """Export dashboard JSON to file.

    Args:
        output_path: Output file path.
        statistics: Flow statistics.
        detections: Detection results.
        title: Dashboard title.

    Returns:
        Path to the written file.
    """
    path = Path(output_path)
    dashboard = generate_dashboard(statistics, detections, title=title)
    path.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    return path
