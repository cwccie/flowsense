"""Feature computation utilities for flow graphs.

Provides functions to compute and normalize node and edge feature
vectors from raw graph statistics. Features are designed for
downstream GNN consumption.
"""

from __future__ import annotations

import numpy as np

from flowsense.graph.builder import FlowGraph


def normalize_features(features: np.ndarray, method: str = "zscore") -> np.ndarray:
    """Normalize feature matrix.

    Args:
        features: Array of shape (N, D).
        method: "zscore" for zero-mean unit-variance, "minmax" for [0,1].

    Returns:
        Normalized feature array of same shape.
    """
    if features.size == 0:
        return features

    if method == "zscore":
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True)
        std = np.where(std == 0, 1.0, std)
        return (features - mean) / std
    elif method == "minmax":
        fmin = features.min(axis=0, keepdims=True)
        fmax = features.max(axis=0, keepdims=True)
        denom = fmax - fmin
        denom = np.where(denom == 0, 1.0, denom)
        return (features - fmin) / denom
    else:
        raise ValueError(f"Unknown normalization method: {method!r}")


def compute_node_features(
    flow_graph: FlowGraph,
    normalize: bool = True,
    method: str = "zscore",
) -> np.ndarray:
    """Compute and optionally normalize node feature matrix.

    Node features (8 dimensions):
        0: connection_count - Total flows involving this IP
        1: bytes_sent - Total outbound bytes
        2: bytes_recv - Total inbound bytes
        3: packets_sent - Total outbound packets
        4: packets_recv - Total inbound packets
        5: port_entropy - Shannon entropy of port diversity
        6: fan_out - Number of unique destination peers
        7: fan_in - Number of unique source peers

    Args:
        flow_graph: FlowGraph instance with computed features.
        normalize: Whether to normalize features.
        method: Normalization method ("zscore" or "minmax").

    Returns:
        Feature array of shape (num_nodes, 8).
    """
    features = flow_graph.node_features.copy()
    if normalize and features.size > 0:
        features = normalize_features(features, method=method)
    return features


def compute_edge_features(
    flow_graph: FlowGraph,
    normalize: bool = True,
    method: str = "zscore",
) -> np.ndarray:
    """Compute and optionally normalize edge feature matrix.

    Edge features (6 dimensions):
        0: flow_count - Number of flows on this edge
        1: total_bytes - Aggregate byte volume
        2: total_packets - Aggregate packet count
        3: mean_duration - Mean flow duration in ms
        4: std_duration - Std deviation of flow durations
        5: num_ports - Number of unique destination ports

    Args:
        flow_graph: FlowGraph instance with computed features.
        normalize: Whether to normalize features.
        method: Normalization method ("zscore" or "minmax").

    Returns:
        Feature array of shape (num_edges, 6).
    """
    features = flow_graph.edge_features.copy()
    if normalize and features.size > 0:
        features = normalize_features(features, method=method)
    return features
