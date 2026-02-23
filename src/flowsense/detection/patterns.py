"""Attack pattern signature detection.

Implements pattern-based detection for common network attack types
using graph structural features. Each detector examines specific
topological and volumetric indicators.

Attack patterns:
    - DDoS: High fan-in to target nodes
    - Port scan: High fan-out with diverse destination ports
    - Lateral movement: New internal-to-internal connections
    - Exfiltration: Unusual outbound volume from internal hosts
"""

from __future__ import annotations

import dataclasses
import ipaddress
from enum import StrEnum
from typing import Any

import numpy as np

from flowsense.graph.builder import FlowGraph
from flowsense.schema import FlowRecord


class AttackPattern(StrEnum):
    """Recognized attack pattern types."""

    DDOS = "ddos"
    PORT_SCAN = "port_scan"
    LATERAL_MOVEMENT = "lateral_movement"
    EXFILTRATION = "exfiltration"


@dataclasses.dataclass(frozen=True)
class DetectionResult:
    """Result of an attack pattern detection.

    Attributes:
        pattern: Type of attack pattern detected.
        confidence: Detection confidence score [0, 1].
        source_ips: IP addresses identified as attack sources.
        target_ips: IP addresses identified as attack targets.
        evidence: Dictionary of supporting evidence metrics.
        description: Human-readable description of the finding.
    """

    pattern: AttackPattern
    confidence: float
    source_ips: list[str]
    target_ips: list[str]
    evidence: dict[str, Any]
    description: str


def _is_internal(ip: str) -> bool:
    """Check if an IP address is in RFC 1918 private space."""
    try:
        addr = ipaddress.ip_address(ip)
        return addr.is_private
    except ValueError:
        return False


def _fan_in_scores(flow_graph: FlowGraph) -> dict[str, int]:
    """Compute fan-in (unique source count) per destination IP."""
    fan_in: dict[str, int] = {}
    for node_ip, idx in flow_graph.node_index.items():
        if flow_graph.node_features.shape[0] > idx:
            fan_in[node_ip] = int(flow_graph.node_features[idx, 7])  # fan_in feature
    return fan_in


def _fan_out_scores(flow_graph: FlowGraph) -> dict[str, int]:
    """Compute fan-out (unique destination count) per source IP."""
    fan_out: dict[str, int] = {}
    for node_ip, idx in flow_graph.node_index.items():
        if flow_graph.node_features.shape[0] > idx:
            fan_out[node_ip] = int(flow_graph.node_features[idx, 6])  # fan_out feature
    return fan_out


def detect_ddos(
    flow_graph: FlowGraph,
    fan_in_threshold: int = 50,
    volume_threshold: int = 1_000_000,
) -> list[DetectionResult]:
    """Detect DDoS patterns based on high fan-in to target nodes.

    A DDoS attack manifests as many unique sources sending traffic
    to a single destination, often with high aggregate volume.

    Args:
        flow_graph: FlowGraph to analyze.
        fan_in_threshold: Minimum unique sources to flag.
        volume_threshold: Minimum inbound bytes to flag.

    Returns:
        List of DetectionResult for each suspected DDoS target.
    """
    results: list[DetectionResult] = []
    fan_in = _fan_in_scores(flow_graph)

    for ip, count in fan_in.items():
        if count < fan_in_threshold:
            continue

        idx = flow_graph.node_index[ip]
        bytes_recv = float(flow_graph.node_features[idx, 2])

        if bytes_recv < volume_threshold:
            continue

        confidence = min(1.0, (count / fan_in_threshold) * 0.5 + (bytes_recv / volume_threshold) * 0.5)

        sources = [
            src for src, dst in flow_graph.graph.edges() if dst == ip
        ]

        results.append(
            DetectionResult(
                pattern=AttackPattern.DDOS,
                confidence=confidence,
                source_ips=sorted(set(sources)),
                target_ips=[ip],
                evidence={
                    "fan_in": count,
                    "bytes_recv": bytes_recv,
                    "unique_sources": len(set(sources)),
                },
                description=(
                    f"Potential DDoS target: {ip} receiving traffic from "
                    f"{count} unique sources ({bytes_recv:.0f} bytes)"
                ),
            )
        )

    return results


def detect_port_scan(
    flow_graph: FlowGraph,
    flows: list[FlowRecord],
    port_threshold: int = 20,
    fan_out_threshold: int = 10,
) -> list[DetectionResult]:
    """Detect port scan patterns based on high fan-out with port diversity.

    Port scanning manifests as a single source contacting many
    destination ports across one or more targets, typically with
    small packet sizes and short durations.

    Args:
        flow_graph: FlowGraph to analyze.
        flows: Original flow records for port analysis.
        port_threshold: Minimum unique destination ports to flag.
        fan_out_threshold: Minimum unique destinations to flag.

    Returns:
        List of DetectionResult for each suspected scanner.
    """
    results: list[DetectionResult] = []

    # Compute per-source port diversity
    src_ports: dict[str, set[int]] = {}
    src_targets: dict[str, set[str]] = {}
    src_bytes: dict[str, int] = {}

    for flow in flows:
        src = flow.src_ip
        if src not in src_ports:
            src_ports[src] = set()
            src_targets[src] = set()
            src_bytes[src] = 0
        src_ports[src].add(flow.dst_port)
        src_targets[src].add(flow.dst_ip)
        src_bytes[src] += flow.bytes_total

    for src_ip, ports in src_ports.items():
        unique_ports = len(ports)
        unique_targets = len(src_targets[src_ip])

        if unique_ports < port_threshold and unique_targets < fan_out_threshold:
            continue

        port_score = min(1.0, unique_ports / (port_threshold * 2))
        target_score = min(1.0, unique_targets / (fan_out_threshold * 2))
        confidence = 0.6 * port_score + 0.4 * target_score

        results.append(
            DetectionResult(
                pattern=AttackPattern.PORT_SCAN,
                confidence=confidence,
                source_ips=[src_ip],
                target_ips=sorted(src_targets[src_ip]),
                evidence={
                    "unique_ports": unique_ports,
                    "unique_targets": unique_targets,
                    "total_bytes": src_bytes[src_ip],
                    "port_entropy": float(np.log2(unique_ports)) if unique_ports > 1 else 0.0,
                },
                description=(
                    f"Potential port scan from {src_ip}: "
                    f"{unique_ports} unique ports across {unique_targets} targets"
                ),
            )
        )

    return results


def detect_lateral_movement(
    flow_graph: FlowGraph,
    flows: list[FlowRecord],
    baseline_edges: set[tuple[str, str]] | None = None,
) -> list[DetectionResult]:
    """Detect lateral movement via new internal-to-internal connections.

    Lateral movement appears as newly observed connections between
    internal hosts that were not present in the baseline graph.

    Args:
        flow_graph: Current FlowGraph to analyze.
        flows: Current flow records.
        baseline_edges: Set of known-good internal edge pairs.
            If None, all internal edges are considered new.

    Returns:
        List of DetectionResult for suspected lateral movement.
    """
    results: list[DetectionResult] = []

    if baseline_edges is None:
        baseline_edges = set()

    # Find internal-to-internal edges
    internal_edges: dict[tuple[str, str], int] = {}
    for flow in flows:
        if _is_internal(flow.src_ip) and _is_internal(flow.dst_ip):
            key = (flow.src_ip, flow.dst_ip)
            internal_edges[key] = internal_edges.get(key, 0) + 1

    new_internal = {
        edge: count
        for edge, count in internal_edges.items()
        if edge not in baseline_edges
    }

    if not new_internal:
        return results

    # Group by source for reporting
    by_source: dict[str, list[tuple[str, int]]] = {}
    for (src, dst), count in new_internal.items():
        if src not in by_source:
            by_source[src] = []
        by_source[src].append((dst, count))

    for src_ip, targets in by_source.items():
        target_ips = [t[0] for t in targets]
        total_flows = sum(t[1] for t in targets)

        confidence = min(1.0, len(target_ips) / 5.0 * 0.7 + total_flows / 100.0 * 0.3)

        results.append(
            DetectionResult(
                pattern=AttackPattern.LATERAL_MOVEMENT,
                confidence=confidence,
                source_ips=[src_ip],
                target_ips=sorted(target_ips),
                evidence={
                    "new_connections": len(target_ips),
                    "total_flows": total_flows,
                },
                description=(
                    f"Potential lateral movement from {src_ip}: "
                    f"{len(target_ips)} new internal connections "
                    f"({total_flows} flows)"
                ),
            )
        )

    return results


def detect_exfiltration(
    flow_graph: FlowGraph,
    flows: list[FlowRecord],
    volume_threshold: int = 10_000_000,
    ratio_threshold: float = 5.0,
) -> list[DetectionResult]:
    """Detect data exfiltration via unusual outbound volume.

    Exfiltration manifests as internal hosts sending abnormally
    high volumes of data to external destinations, especially
    when the outbound/inbound ratio is atypically high.

    Args:
        flow_graph: FlowGraph to analyze.
        flows: Original flow records.
        volume_threshold: Minimum outbound bytes to external IPs.
        ratio_threshold: Minimum outbound/inbound byte ratio.

    Returns:
        List of DetectionResult for suspected exfiltration sources.
    """
    results: list[DetectionResult] = []

    # Compute per-internal-IP outbound to external
    outbound: dict[str, int] = {}
    inbound: dict[str, int] = {}
    external_targets: dict[str, set[str]] = {}

    for flow in flows:
        if _is_internal(flow.src_ip) and not _is_internal(flow.dst_ip):
            outbound[flow.src_ip] = outbound.get(flow.src_ip, 0) + flow.bytes_total
            if flow.src_ip not in external_targets:
                external_targets[flow.src_ip] = set()
            external_targets[flow.src_ip].add(flow.dst_ip)

        if not _is_internal(flow.src_ip) and _is_internal(flow.dst_ip):
            inbound[flow.dst_ip] = inbound.get(flow.dst_ip, 0) + flow.bytes_total

    for src_ip, out_bytes in outbound.items():
        if out_bytes < volume_threshold:
            continue

        in_bytes = inbound.get(src_ip, 1)
        ratio = out_bytes / max(in_bytes, 1)

        if ratio < ratio_threshold:
            continue

        targets = external_targets.get(src_ip, set())
        vol_score = min(1.0, out_bytes / (volume_threshold * 5))
        ratio_score = min(1.0, ratio / (ratio_threshold * 3))
        confidence = 0.5 * vol_score + 0.5 * ratio_score

        results.append(
            DetectionResult(
                pattern=AttackPattern.EXFILTRATION,
                confidence=confidence,
                source_ips=[src_ip],
                target_ips=sorted(targets),
                evidence={
                    "outbound_bytes": out_bytes,
                    "inbound_bytes": in_bytes,
                    "ratio": ratio,
                    "external_targets": len(targets),
                },
                description=(
                    f"Potential data exfiltration from {src_ip}: "
                    f"{out_bytes:,} bytes outbound "
                    f"(ratio {ratio:.1f}x) to {len(targets)} external targets"
                ),
            )
        )

    return results


def detect_all(
    flow_graph: FlowGraph,
    flows: list[FlowRecord],
    baseline_edges: set[tuple[str, str]] | None = None,
    ddos_fan_in: int = 50,
    scan_port_threshold: int = 20,
    exfil_volume: int = 10_000_000,
) -> list[DetectionResult]:
    """Run all attack pattern detectors.

    Args:
        flow_graph: FlowGraph to analyze.
        flows: Original flow records.
        baseline_edges: Known-good internal edges for lateral movement.
        ddos_fan_in: Fan-in threshold for DDoS detection.
        scan_port_threshold: Port threshold for scan detection.
        exfil_volume: Volume threshold for exfiltration detection.

    Returns:
        Combined list of all DetectionResult instances, sorted by
        confidence (highest first).
    """
    all_results: list[DetectionResult] = []

    all_results.extend(detect_ddos(flow_graph, fan_in_threshold=ddos_fan_in))
    all_results.extend(
        detect_port_scan(flow_graph, flows, port_threshold=scan_port_threshold)
    )
    all_results.extend(
        detect_lateral_movement(flow_graph, flows, baseline_edges=baseline_edges)
    )
    all_results.extend(
        detect_exfiltration(flow_graph, flows, volume_threshold=exfil_volume)
    )

    all_results.sort(key=lambda r: r.confidence, reverse=True)
    return all_results
