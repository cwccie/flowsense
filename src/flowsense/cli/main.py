"""FlowSense CLI entry point.

Provides commands for flow ingestion, anomaly detection, model
training, and dashboard export.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import click

from flowsense import __version__


def _setup_logging(verbose: bool) -> None:
    """Configure logging for CLI output."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )


def _write_json(data: Any, output: str | None) -> None:
    """Write JSON data to file or stdout."""
    text = json.dumps(data, indent=2, default=str)
    if output:
        Path(output).write_text(text, encoding="utf-8")
        logging.getLogger("flowsense.cli").info("Output written to %s", output)
    else:
        click.echo(text)


@click.group()
@click.version_option(version=__version__, prog_name="flowsense")
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging.")
@click.pass_context
def cli(ctx: click.Context, verbose: bool) -> None:
    """FlowSense: GNN-based NetFlow anomaly detector."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    _setup_logging(verbose)


@cli.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["netflow_v5", "netflow_v9", "sflow", "ipfix", "auto"]),
    default="auto",
    help="Flow record format.",
)
@click.option("-o", "--output", type=click.Path(), help="Output JSON file path.")
@click.option("--stats", is_flag=True, help="Include ingestion statistics.")
@click.pass_context
def ingest(
    ctx: click.Context,
    input_file: str,
    fmt: str,
    output: str | None,
    stats: bool,
) -> None:
    """Ingest and normalize flow records from a JSON file."""
    from flowsense.ingestion import load_flows_from_file

    logger = logging.getLogger("flowsense.cli.ingest")
    logger.info("Ingesting flows from %s (format: %s)", input_file, fmt)

    format_arg = None if fmt == "auto" else fmt
    flows = load_flows_from_file(input_file, fmt=format_arg)
    logger.info("Parsed %d flow records", len(flows))

    result: dict[str, Any] = {
        "flow_count": len(flows),
        "flows": [f.to_dict() for f in flows],
    }

    if stats:
        from flowsense.dashboard import generate_flow_statistics
        from flowsense.graph import build_graph

        graph = build_graph(flows)
        result["statistics"] = generate_flow_statistics(flows, graph)

    _write_json(result, output)


@cli.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["netflow_v5", "netflow_v9", "sflow", "ipfix", "auto"]),
    default="auto",
    help="Flow record format.",
)
@click.option("-o", "--output", type=click.Path(), help="Output JSON file path.")
@click.option(
    "--model",
    "model_type",
    type=click.Choice(["gcn", "gat"]),
    default="gcn",
    help="GNN model architecture.",
)
@click.option(
    "--threshold",
    type=float,
    default=2.0,
    help="Anomaly score threshold (z-score).",
)
@click.option(
    "--ddos-fan-in",
    type=int,
    default=50,
    help="DDoS fan-in threshold.",
)
@click.option(
    "--scan-ports",
    type=int,
    default=20,
    help="Port scan port-count threshold.",
)
@click.option(
    "--window",
    type=float,
    default=300.0,
    help="Temporal window size in seconds.",
)
@click.pass_context
def detect(
    ctx: click.Context,
    input_file: str,
    fmt: str,
    output: str | None,
    model_type: str,
    threshold: float,
    ddos_fan_in: int,
    scan_ports: int,
    window: float,
) -> None:
    """Run anomaly detection on flow records."""
    from flowsense.detection import detect_all
    from flowsense.graph import build_graph
    from flowsense.ingestion import load_flows_from_file
    from flowsense.models import AnomalyScorer, NodeClassifier
    from flowsense.temporal import TemporalAnalyzer, create_windows

    logger = logging.getLogger("flowsense.cli.detect")
    logger.info("Loading flows from %s", input_file)

    format_arg = None if fmt == "auto" else fmt
    flows = load_flows_from_file(input_file, fmt=format_arg)
    logger.info("Loaded %d flow records", len(flows))

    # Build graph
    flow_graph = build_graph(flows)
    logger.info(
        "Graph: %d nodes, %d edges", flow_graph.num_nodes, flow_graph.num_edges
    )

    # GNN anomaly scoring
    if flow_graph.num_nodes > 0:
        scorer = AnomalyScorer.create(
            in_features=flow_graph.node_features.shape[1],
            threshold=threshold,
            seed=42,
        )
        anomaly_flags, anomaly_scores = scorer.detect(flow_graph)

        classifier = NodeClassifier.create(
            in_features=flow_graph.node_features.shape[1],
            model_type=model_type,  # type: ignore[arg-type]
            seed=42,
        )
        class_probs = classifier.predict_proba(flow_graph)
    else:
        anomaly_flags = []
        anomaly_scores = []
        class_probs = []

    # Pattern-based detection
    pattern_results = detect_all(
        flow_graph,
        flows,
        ddos_fan_in=ddos_fan_in,
        scan_port_threshold=scan_ports,
    )
    logger.info("Pattern detections: %d", len(pattern_results))

    # Temporal analysis
    windows = create_windows(flows, window_seconds=window)
    analyzer = TemporalAnalyzer()
    topology_changes = analyzer.detect_topology_changes(windows)
    volume_anomalies = analyzer.detect_volume_anomalies(windows)
    logger.info(
        "Temporal: %d windows, %d topology changes, %d volume anomalies",
        len(windows),
        len(topology_changes),
        len(volume_anomalies),
    )

    # Build result
    index_to_ip = {idx: ip for ip, idx in flow_graph.node_index.items()}
    node_results = []
    for idx in range(flow_graph.num_nodes):
        ip = index_to_ip[idx]
        node_results.append({
            "ip": ip,
            "anomaly_score": float(anomaly_scores[idx]) if len(anomaly_scores) > idx else 0.0,
            "is_anomaly": bool(anomaly_flags[idx]) if len(anomaly_flags) > idx else False,
            "class_probs": [float(p) for p in class_probs[idx]] if len(class_probs) > idx else [],
        })

    result: dict[str, Any] = {
        "summary": {
            "total_flows": len(flows),
            "graph_nodes": flow_graph.num_nodes,
            "graph_edges": flow_graph.num_edges,
            "anomalous_nodes": int(sum(1 for f in anomaly_flags if f)),
            "pattern_detections": len(pattern_results),
            "topology_changes": len(topology_changes),
            "volume_anomalies": len(volume_anomalies),
            "temporal_windows": len(windows),
        },
        "nodes": node_results,
        "pattern_detections": [
            {
                "pattern": d.pattern.value,
                "confidence": d.confidence,
                "sources": d.source_ips,
                "targets": d.target_ips,
                "evidence": d.evidence,
                "description": d.description,
            }
            for d in pattern_results
        ],
        "topology_changes": [
            {
                "window": c.window_index,
                "timestamp": c.timestamp,
                "new_nodes": c.new_nodes,
                "removed_nodes": c.removed_nodes,
                "new_edges": c.new_edges,
                "removed_edges": c.removed_edges,
                "change_score": c.change_score,
            }
            for c in topology_changes
        ],
        "volume_anomalies": [
            {
                "window": v.window_index,
                "timestamp": v.timestamp,
                "ip": v.ip,
                "metric": v.metric,
                "current_value": v.current_value,
                "baseline_mean": v.baseline_mean,
                "z_score": v.z_score,
            }
            for v in volume_anomalies
        ],
    }

    _write_json(result, output)


@cli.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["netflow_v5", "netflow_v9", "sflow", "ipfix", "auto"]),
    default="auto",
    help="Flow record format.",
)
@click.option(
    "--model",
    "model_type",
    type=click.Choice(["gcn", "gat"]),
    default="gcn",
    help="GNN model architecture.",
)
@click.option("--epochs", type=int, default=100, help="Training epochs.")
@click.option("--lr", type=float, default=0.01, help="Learning rate.")
@click.option("-o", "--output", type=click.Path(), help="Output model file.")
@click.pass_context
def train(
    ctx: click.Context,
    input_file: str,
    fmt: str,
    model_type: str,
    epochs: int,
    lr: float,
    output: str | None,
) -> None:
    """Train a GNN model on labeled flow data.

    The input file should contain flow records with an additional
    'label' field (0=normal, 1=suspicious).
    """
    import numpy as np

    from flowsense.graph import build_graph
    from flowsense.ingestion import load_flows_from_file
    from flowsense.models import NodeClassifier

    logger = logging.getLogger("flowsense.cli.train")
    logger.info("Loading training data from %s", input_file)

    format_arg = None if fmt == "auto" else fmt
    flows = load_flows_from_file(input_file, fmt=format_arg)
    flow_graph = build_graph(flows)

    # Extract labels from raw field
    labels = np.zeros(flow_graph.num_nodes, dtype=np.int64)
    ip_labels: dict[str, int] = {}
    for flow in flows:
        label = flow.raw.get("label", 0)
        ip_labels[flow.src_ip] = max(ip_labels.get(flow.src_ip, 0), int(label))
        ip_labels[flow.dst_ip] = max(ip_labels.get(flow.dst_ip, 0), int(label))

    for ip, idx in flow_graph.node_index.items():
        labels[idx] = ip_labels.get(ip, 0)

    classifier = NodeClassifier.create(
        in_features=flow_graph.node_features.shape[1],
        model_type=model_type,  # type: ignore[arg-type]
        seed=42,
    )

    logger.info("Training %s model for %d epochs", model_type, epochs)

    # Simple gradient-free training via random perturbation
    # (demonstration; production would use proper backprop)
    best_loss = classifier.loss(flow_graph, labels)
    logger.info("Initial loss: %.4f", best_loss)

    for epoch in range(epochs):
        # Perturb weights slightly
        if model_type == "gcn":
            for layer in classifier.model.layers:  # type: ignore[union-attr]
                noise = np.random.randn(*layer.weight.shape).astype(np.float32) * lr
                layer.weight = layer.weight + noise

        current_loss = classifier.loss(flow_graph, labels)
        if current_loss < best_loss:
            best_loss = current_loss

        if (epoch + 1) % 10 == 0:
            logger.info("Epoch %d/%d - loss: %.4f", epoch + 1, epochs, best_loss)

    logger.info("Training complete. Final loss: %.4f", best_loss)

    result: dict[str, Any] = {
        "model_type": model_type,
        "epochs": epochs,
        "final_loss": best_loss,
        "num_nodes": flow_graph.num_nodes,
        "num_edges": flow_graph.num_edges,
    }

    if output:
        _write_json(result, output)
    else:
        _write_json(result, None)


@cli.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["netflow_v5", "netflow_v9", "sflow", "ipfix", "auto"]),
    default="auto",
    help="Flow record format.",
)
@click.option("-o", "--output", type=click.Path(), help="Output dashboard JSON file.")
@click.option("--title", default="FlowSense Dashboard", help="Dashboard title.")
@click.option(
    "--alerts/--no-alerts",
    default=True,
    help="Include alert rules.",
)
@click.pass_context
def dashboard(
    ctx: click.Context,
    input_file: str,
    fmt: str,
    output: str | None,
    title: str,
    alerts: bool,
) -> None:
    """Generate a Grafana-compatible dashboard from flow data."""
    from flowsense.dashboard import (
        generate_alert_rules,
        generate_dashboard,
        generate_flow_statistics,
    )
    from flowsense.detection import detect_all
    from flowsense.graph import build_graph
    from flowsense.ingestion import load_flows_from_file

    logger = logging.getLogger("flowsense.cli.dashboard")
    logger.info("Generating dashboard from %s", input_file)

    format_arg = None if fmt == "auto" else fmt
    flows = load_flows_from_file(input_file, fmt=format_arg)
    flow_graph = build_graph(flows)

    statistics = generate_flow_statistics(flows, flow_graph)
    detections = detect_all(flow_graph, flows)
    dash = generate_dashboard(statistics, detections, title=title)

    if alerts:
        alert_rules = generate_alert_rules(detections)
        dash["alert_rules"] = alert_rules

    _write_json(dash, output)
