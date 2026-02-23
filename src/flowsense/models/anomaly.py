"""Anomaly scoring and node classification.

Combines GNN embeddings with statistical methods to produce
per-node anomaly scores and classifications. Supports both
supervised (with labels) and unsupervised (reconstruction error)
approaches.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np

from flowsense.graph.builder import FlowGraph
from flowsense.models.gat import GATModel
from flowsense.models.gcn import GCNModel


def _cross_entropy_loss(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Compute cross-entropy loss.

    Args:
        predictions: Probability matrix (N, C).
        labels: Integer label array (N,).

    Returns:
        Mean cross-entropy loss.
    """
    n = predictions.shape[0]
    if n == 0:
        return 0.0
    clipped = np.clip(predictions, 1e-8, 1.0 - 1e-8)
    log_probs = -np.log(clipped[np.arange(n), labels])
    return float(np.mean(log_probs))


@dataclasses.dataclass
class NodeClassifier:
    """GNN-based node classifier for normal/suspicious labels.

    Attributes:
        model_type: Which GNN architecture to use ("gcn" or "gat").
        model: The GNN model instance.
        num_classes: Number of output classes.
    """

    model_type: Literal["gcn", "gat"]
    model: GCNModel | GATModel
    num_classes: int = 2

    @classmethod
    def create(
        cls,
        in_features: int,
        hidden_dim: int = 32,
        num_classes: int = 2,
        model_type: Literal["gcn", "gat"] = "gcn",
        seed: int | None = None,
    ) -> NodeClassifier:
        """Create a node classifier.

        Args:
            in_features: Input feature dimension per node.
            hidden_dim: Hidden layer dimension.
            num_classes: Number of output classes.
            model_type: GNN architecture ("gcn" or "gat").
            seed: Random seed.

        Returns:
            Initialized NodeClassifier.
        """
        if model_type == "gcn":
            model = GCNModel.create(
                layer_dims=[in_features, hidden_dim, num_classes],
                seed=seed,
            )
        elif model_type == "gat":
            model = GATModel.create(
                in_features=in_features,
                hidden_dim=hidden_dim,
                out_features=num_classes,
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type!r}")

        return cls(model_type=model_type, model=model, num_classes=num_classes)

    def classify(self, flow_graph: FlowGraph) -> np.ndarray:
        """Classify nodes as normal (0) or suspicious (1).

        Args:
            flow_graph: FlowGraph with computed features.

        Returns:
            Integer class labels (num_nodes,).
        """
        probs = self.predict_proba(flow_graph)
        return np.argmax(probs, axis=1)

    def predict_proba(self, flow_graph: FlowGraph) -> np.ndarray:
        """Return class probabilities for each node.

        Args:
            flow_graph: FlowGraph with computed features.

        Returns:
            Probability matrix (num_nodes, num_classes).
        """
        if flow_graph.num_nodes == 0:
            return np.zeros((0, self.num_classes), dtype=np.float32)

        features = flow_graph.node_features

        if self.model_type == "gcn":
            adj_norm = flow_graph.normalized_adjacency()
            return self.model.predict(adj_norm, features)
        else:
            adj = flow_graph.adjacency_matrix()
            adj = adj + np.eye(flow_graph.num_nodes, dtype=np.float32)
            return self.model.predict(adj, features)

    def loss(
        self,
        flow_graph: FlowGraph,
        labels: np.ndarray,
    ) -> float:
        """Compute classification loss.

        Args:
            flow_graph: FlowGraph with computed features.
            labels: Ground truth labels (num_nodes,).

        Returns:
            Cross-entropy loss value.
        """
        probs = self.predict_proba(flow_graph)
        return _cross_entropy_loss(probs, labels)


@dataclasses.dataclass
class AnomalyScorer:
    """Unsupervised anomaly scoring using GNN embeddings.

    Computes anomaly scores based on reconstruction error:
    nodes whose embeddings diverge significantly from the
    neighborhood mean are flagged as anomalous.

    Attributes:
        model: GCN model for producing embeddings.
        embedding_dim: Dimension of the embedding space.
        threshold: Score threshold for anomaly flag.
    """

    model: GCNModel
    embedding_dim: int
    threshold: float = 2.0

    @classmethod
    def create(
        cls,
        in_features: int,
        embedding_dim: int = 16,
        threshold: float = 2.0,
        seed: int | None = None,
    ) -> AnomalyScorer:
        """Create an anomaly scorer.

        Args:
            in_features: Input feature dimension.
            embedding_dim: Embedding space dimension.
            threshold: Z-score threshold for anomaly detection.
            seed: Random seed.

        Returns:
            Initialized AnomalyScorer.
        """
        model = GCNModel.create(
            layer_dims=[in_features, embedding_dim * 2, embedding_dim],
            seed=seed,
        )
        return cls(model=model, embedding_dim=embedding_dim, threshold=threshold)

    def score(self, flow_graph: FlowGraph) -> np.ndarray:
        """Compute per-node anomaly scores.

        Uses reconstruction error: the L2 distance between each node's
        embedding and the mean embedding of its neighbors. High scores
        indicate the node behaves differently from its neighborhood.

        Args:
            flow_graph: FlowGraph with computed features.

        Returns:
            Anomaly score array (num_nodes,). Higher = more anomalous.
        """
        if flow_graph.num_nodes == 0:
            return np.zeros(0, dtype=np.float32)

        adj_norm = flow_graph.normalized_adjacency()
        features = flow_graph.node_features

        embeddings = self.model.forward(adj_norm, features, training=False)

        # Neighbor mean via adjacency aggregation (without self)
        adj_no_self = flow_graph.adjacency_matrix()
        degree = adj_no_self.sum(axis=1, keepdims=True)
        degree = np.where(degree == 0, 1.0, degree)
        neighbor_mean = (adj_no_self @ embeddings) / degree

        # Reconstruction error (L2 distance from neighborhood mean)
        diff = embeddings - neighbor_mean
        scores = np.sqrt((diff**2).sum(axis=1))

        return scores.astype(np.float32)

    def detect(self, flow_graph: FlowGraph) -> tuple[np.ndarray, np.ndarray]:
        """Detect anomalous nodes.

        Args:
            flow_graph: FlowGraph with computed features.

        Returns:
            Tuple of (anomaly_flags, scores) where anomaly_flags is
            a boolean array and scores is the raw anomaly scores.
        """
        scores = self.score(flow_graph)
        if scores.size == 0:
            return np.zeros(0, dtype=bool), scores

        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        if std_score == 0:
            return np.zeros(scores.shape, dtype=bool), scores

        z_scores = (scores - mean_score) / std_score
        flags = z_scores > self.threshold
        return flags, scores
