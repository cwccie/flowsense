"""Temporal analysis across time-windowed graph snapshots.

Detects topology changes, new connections, and volume anomalies
by comparing consecutive graph snapshots. This implements the
temporal dimension of the NVIDIA 2024 GNN approach.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from flowsense.temporal.windows import TimeWindow


@dataclasses.dataclass(frozen=True)
class TopologyChange:
    """Detected topology change between windows.

    Attributes:
        window_index: Index of the window where change was detected.
        timestamp: Start time of the detection window.
        new_nodes: IP addresses that appeared for the first time.
        removed_nodes: IP addresses that disappeared.
        new_edges: New communication pairs (src, dst).
        removed_edges: Communication pairs that stopped.
        change_score: Normalized topology change magnitude [0, 1].
    """

    window_index: int
    timestamp: float
    new_nodes: list[str]
    removed_nodes: list[str]
    new_edges: list[tuple[str, str]]
    removed_edges: list[tuple[str, str]]
    change_score: float


@dataclasses.dataclass(frozen=True)
class VolumeAnomaly:
    """Detected volume anomaly in a time window.

    Attributes:
        window_index: Index of the anomalous window.
        timestamp: Start time of the anomalous window.
        ip: IP address exhibiting anomalous volume.
        metric: Which metric is anomalous (bytes, packets, flows).
        current_value: Observed value in this window.
        baseline_mean: Historical mean of the metric.
        baseline_std: Historical standard deviation.
        z_score: How many standard deviations from the mean.
    """

    window_index: int
    timestamp: float
    ip: str
    metric: str
    current_value: float
    baseline_mean: float
    baseline_std: float
    z_score: float


@dataclasses.dataclass
class TemporalAnalyzer:
    """Analyze temporal patterns across graph snapshots.

    Attributes:
        volume_threshold: Z-score threshold for volume anomalies.
        topology_threshold: Change score threshold for alerts.
        baseline_windows: Minimum windows needed for baseline.
    """

    volume_threshold: float = 3.0
    topology_threshold: float = 0.3
    baseline_windows: int = 3

    def detect_topology_changes(
        self,
        windows: list[TimeWindow],
    ) -> list[TopologyChange]:
        """Detect topology changes between consecutive windows.

        Compares node sets and edge sets between adjacent windows
        to identify structural shifts in the communication graph.

        Args:
            windows: Time-ordered list of graph snapshots.

        Returns:
            List of TopologyChange instances for windows with changes.
        """
        changes: list[TopologyChange] = []

        for i in range(1, len(windows)):
            prev_nodes = set(windows[i - 1].graph.node_index.keys())
            curr_nodes = set(windows[i].graph.node_index.keys())

            prev_edges = set(windows[i - 1].graph.graph.edges())
            curr_edges = set(windows[i].graph.graph.edges())

            new_nodes = sorted(curr_nodes - prev_nodes)
            removed_nodes = sorted(prev_nodes - curr_nodes)
            new_edges = sorted(curr_edges - prev_edges)
            removed_edges = sorted(prev_edges - curr_edges)

            total_elements = len(prev_nodes | curr_nodes) + len(prev_edges | curr_edges)
            if total_elements == 0:
                change_score = 0.0
            else:
                changed = (
                    len(new_nodes)
                    + len(removed_nodes)
                    + len(new_edges)
                    + len(removed_edges)
                )
                change_score = min(1.0, changed / total_elements)

            if change_score > 0:
                changes.append(
                    TopologyChange(
                        window_index=i,
                        timestamp=windows[i].start,
                        new_nodes=new_nodes,
                        removed_nodes=removed_nodes,
                        new_edges=new_edges,
                        removed_edges=removed_edges,
                        change_score=change_score,
                    )
                )

        return changes

    def detect_volume_anomalies(
        self,
        windows: list[TimeWindow],
    ) -> list[VolumeAnomaly]:
        """Detect volume anomalies using rolling baseline statistics.

        Computes per-IP byte volumes in each window and flags IPs
        whose current volume deviates significantly from the baseline
        established by preceding windows.

        Args:
            windows: Time-ordered list of graph snapshots.

        Returns:
            List of VolumeAnomaly instances.
        """
        anomalies: list[VolumeAnomaly] = []

        if len(windows) <= self.baseline_windows:
            return anomalies

        # Build per-IP volume history
        ip_volumes: dict[str, list[tuple[int, float]]] = {}

        for idx, window in enumerate(windows):
            for flow in window.flows:
                for ip, vol in [
                    (flow.src_ip, float(flow.bytes_total)),
                    (flow.dst_ip, float(flow.bytes_total)),
                ]:
                    if ip not in ip_volumes:
                        ip_volumes[ip] = []
                    ip_volumes[ip].append((idx, vol))

        # Aggregate per-window volumes
        ip_window_volumes: dict[str, dict[int, float]] = {}
        for ip, entries in ip_volumes.items():
            ip_window_volumes[ip] = {}
            for widx, vol in entries:
                ip_window_volumes[ip][widx] = ip_window_volumes[ip].get(widx, 0) + vol

        # Detect anomalies using rolling baseline
        for ip, window_vols in ip_window_volumes.items():
            sorted_indices = sorted(window_vols.keys())
            for i, widx in enumerate(sorted_indices):
                if i < self.baseline_windows:
                    continue

                baseline_vals = [
                    window_vols.get(sorted_indices[j], 0.0)
                    for j in range(max(0, i - self.baseline_windows), i)
                ]

                if not baseline_vals:
                    continue

                mean_val = float(np.mean(baseline_vals))
                std_val = float(np.std(baseline_vals))

                if std_val == 0:
                    continue

                current = window_vols[widx]
                z = (current - mean_val) / std_val

                if abs(z) > self.volume_threshold:
                    anomalies.append(
                        VolumeAnomaly(
                            window_index=widx,
                            timestamp=windows[widx].start,
                            ip=ip,
                            metric="bytes",
                            current_value=current,
                            baseline_mean=mean_val,
                            baseline_std=std_val,
                            z_score=z,
                        )
                    )

        return anomalies
