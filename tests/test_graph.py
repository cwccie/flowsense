"""Tests for graph construction and feature computation."""

from __future__ import annotations

import numpy as np

from flowsense.graph import build_graph, compute_edge_features, compute_node_features
from flowsense.graph.features import normalize_features
from flowsense.schema import FlowRecord


def test_build_graph_basic(sample_flows: list[FlowRecord]) -> None:
    """Build graph from sample flows and verify structure."""
    graph = build_graph(sample_flows)
    assert graph.num_nodes > 0
    assert graph.num_edges > 0
    assert graph.flow_count == len(sample_flows)


def test_build_graph_node_index(sample_flows: list[FlowRecord]) -> None:
    """Node index maps all IPs correctly."""
    graph = build_graph(sample_flows)
    all_ips = set()
    for f in sample_flows:
        all_ips.add(f.src_ip)
        all_ips.add(f.dst_ip)
    assert set(graph.node_index.keys()) == all_ips


def test_build_graph_features_shape(sample_flows: list[FlowRecord]) -> None:
    """Node and edge features have correct shapes."""
    graph = build_graph(sample_flows)
    assert graph.node_features.shape[0] == graph.num_nodes
    assert graph.node_features.shape[1] == 8  # 8 node features
    assert graph.edge_features.shape[1] == 6  # 6 edge features


def test_build_graph_empty() -> None:
    """Build graph from empty flow list."""
    graph = build_graph([])
    assert graph.num_nodes == 0
    assert graph.num_edges == 0
    assert graph.flow_count == 0


def test_adjacency_matrix(sample_flows: list[FlowRecord]) -> None:
    """Adjacency matrix has correct shape and values."""
    graph = build_graph(sample_flows)
    adj = graph.adjacency_matrix()
    assert adj.shape == (graph.num_nodes, graph.num_nodes)
    assert adj.dtype == np.float32
    # All values should be 0 or 1
    assert set(np.unique(adj)).issubset({0.0, 1.0})


def test_normalized_adjacency(sample_flows: list[FlowRecord]) -> None:
    """Normalized adjacency has correct properties."""
    graph = build_graph(sample_flows)
    adj_norm = graph.normalized_adjacency()
    assert adj_norm.shape == (graph.num_nodes, graph.num_nodes)
    # Diagonal should have self-loop contribution
    assert all(adj_norm[i, i] > 0 for i in range(graph.num_nodes))


def test_degree_matrix(sample_flows: list[FlowRecord]) -> None:
    """Degree matrix is diagonal."""
    graph = build_graph(sample_flows)
    deg = graph.degree_matrix()
    assert deg.shape == (graph.num_nodes, graph.num_nodes)
    # Off-diagonal should be zero
    for i in range(graph.num_nodes):
        for j in range(graph.num_nodes):
            if i != j:
                assert deg[i, j] == 0.0


def test_compute_node_features_normalized(sample_flows: list[FlowRecord]) -> None:
    """Node features can be normalized."""
    graph = build_graph(sample_flows)
    features = compute_node_features(graph, normalize=True, method="zscore")
    assert features.shape == graph.node_features.shape
    # Z-scored features should have near-zero mean per column
    means = features.mean(axis=0)
    for m in means:
        assert abs(m) < 1e-5


def test_compute_edge_features_minmax(sample_flows: list[FlowRecord]) -> None:
    """Edge features can be min-max normalized."""
    graph = build_graph(sample_flows)
    features = compute_edge_features(graph, normalize=True, method="minmax")
    assert features.shape == graph.edge_features.shape
    assert features.min() >= -1e-7
    assert features.max() <= 1.0 + 1e-7


def test_normalize_features_unknown_method() -> None:
    """Raise ValueError for unknown normalization method."""
    import pytest

    features = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="Unknown normalization"):
        normalize_features(features, method="invalid")
