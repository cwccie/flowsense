"""Tests for GNN model implementations."""

from __future__ import annotations

import numpy as np

from flowsense.graph import build_graph
from flowsense.models import AnomalyScorer, GATLayer, GATModel, GCNLayer, GCNModel, NodeClassifier
from flowsense.schema import FlowRecord


def test_gcn_layer_create() -> None:
    """GCN layer initializes with correct shapes."""
    layer = GCNLayer.create(in_features=8, out_features=16, seed=42)
    assert layer.weight.shape == (8, 16)
    assert layer.bias.shape == (16,)
    assert layer.activation is True


def test_gcn_layer_forward() -> None:
    """GCN layer produces output of correct shape."""
    layer = GCNLayer.create(in_features=4, out_features=8, seed=42)
    n = 5
    adj = np.eye(n, dtype=np.float32)
    features = np.random.randn(n, 4).astype(np.float32)
    output = layer.forward(adj, features)
    assert output.shape == (n, 8)
    # With ReLU, no negative values
    assert output.min() >= 0


def test_gcn_model_create() -> None:
    """GCN model creates correct number of layers."""
    model = GCNModel.create(layer_dims=[8, 32, 16, 2], seed=42)
    assert len(model.layers) == 3


def test_gcn_model_forward() -> None:
    """GCN model forward pass produces correct output shape."""
    model = GCNModel.create(layer_dims=[8, 16, 2], seed=42)
    n = 10
    adj = np.eye(n, dtype=np.float32)
    features = np.random.randn(n, 8).astype(np.float32)
    output = model.forward(adj, features)
    assert output.shape == (n, 2)


def test_gcn_model_predict() -> None:
    """GCN model predict returns valid probabilities."""
    model = GCNModel.create(layer_dims=[8, 16, 2], seed=42)
    n = 10
    adj = np.eye(n, dtype=np.float32)
    features = np.random.randn(n, 8).astype(np.float32)
    probs = model.predict(adj, features)
    assert probs.shape == (n, 2)
    # Probabilities sum to 1
    row_sums = probs.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)


def test_gcn_model_min_dims() -> None:
    """GCN model requires at least 2 dimensions."""
    import pytest

    with pytest.raises(ValueError, match="at least input and output"):
        GCNModel.create(layer_dims=[8])


def test_gat_layer_create() -> None:
    """GAT layer initializes with multi-head attention."""
    layer = GATLayer.create(
        in_features=8,
        out_features=4,
        num_heads=4,
        seed=42,
    )
    assert len(layer.weights) == 4
    assert len(layer.attn_src) == 4
    assert layer.weights[0].shape == (8, 4)


def test_gat_layer_forward() -> None:
    """GAT layer produces output with correct concatenated shape."""
    layer = GATLayer.create(
        in_features=8,
        out_features=4,
        num_heads=3,
        concat=True,
        seed=42,
    )
    n = 5
    adj = np.eye(n, dtype=np.float32)
    features = np.random.randn(n, 8).astype(np.float32)
    output = layer.forward(adj, features)
    assert output.shape == (n, 12)  # 4 * 3 heads


def test_gat_layer_average_heads() -> None:
    """GAT layer with concat=False averages head outputs."""
    layer = GATLayer.create(
        in_features=8,
        out_features=4,
        num_heads=3,
        concat=False,
        seed=42,
    )
    n = 5
    adj = np.eye(n, dtype=np.float32)
    features = np.random.randn(n, 8).astype(np.float32)
    output = layer.forward(adj, features)
    assert output.shape == (n, 4)  # averaged, not concatenated


def test_gat_model_create() -> None:
    """GAT model creates with correct architecture."""
    model = GATModel.create(
        in_features=8,
        hidden_dim=16,
        out_features=2,
        num_heads=4,
        num_layers=2,
        seed=42,
    )
    assert len(model.layers) == 2


def test_gat_model_predict() -> None:
    """GAT model predict returns valid probabilities."""
    model = GATModel.create(
        in_features=8,
        hidden_dim=8,
        out_features=2,
        num_heads=2,
        seed=42,
    )
    n = 5
    adj = np.eye(n, dtype=np.float32)
    features = np.random.randn(n, 8).astype(np.float32)
    probs = model.predict(adj, features)
    assert probs.shape == (n, 2)
    row_sums = probs.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)


def test_node_classifier_gcn(sample_flows: list[FlowRecord]) -> None:
    """NodeClassifier with GCN produces valid classifications."""
    graph = build_graph(sample_flows)
    classifier = NodeClassifier.create(
        in_features=8,
        model_type="gcn",
        seed=42,
    )
    labels = classifier.classify(graph)
    assert labels.shape == (graph.num_nodes,)
    assert set(np.unique(labels)).issubset({0, 1})


def test_node_classifier_gat(sample_flows: list[FlowRecord]) -> None:
    """NodeClassifier with GAT produces valid classifications."""
    graph = build_graph(sample_flows)
    classifier = NodeClassifier.create(
        in_features=8,
        model_type="gat",
        seed=42,
    )
    labels = classifier.classify(graph)
    assert labels.shape == (graph.num_nodes,)


def test_node_classifier_empty_graph() -> None:
    """NodeClassifier handles empty graph gracefully."""
    graph = build_graph([])
    classifier = NodeClassifier.create(in_features=8, seed=42)
    probs = classifier.predict_proba(graph)
    assert probs.shape == (0, 2)


def test_anomaly_scorer(sample_flows: list[FlowRecord]) -> None:
    """AnomalyScorer produces valid anomaly scores."""
    graph = build_graph(sample_flows)
    scorer = AnomalyScorer.create(in_features=8, seed=42)
    scores = scorer.score(graph)
    assert scores.shape == (graph.num_nodes,)
    assert all(s >= 0 for s in scores)


def test_anomaly_scorer_detect(sample_flows: list[FlowRecord]) -> None:
    """AnomalyScorer detect returns flags and scores."""
    graph = build_graph(sample_flows)
    scorer = AnomalyScorer.create(in_features=8, seed=42)
    flags, scores = scorer.detect(graph)
    assert flags.shape == scores.shape
    assert flags.dtype == bool
