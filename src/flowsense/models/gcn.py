"""Graph Convolutional Network (GCN) implementation.

Pure numpy implementation of the GCN message-passing layer from
Kipf & Welling (2017), adapted for network flow anomaly detection.
Uses the normalized adjacency D^{-1/2}(A+I)D^{-1/2} formulation.

References:
    - Kipf & Welling, "Semi-Supervised Classification with Graph
      Convolutional Networks", ICLR 2017
    - NVIDIA, "Graph Neural Networks for Network Flow Analysis", 2024
"""

from __future__ import annotations

import dataclasses

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    """ReLU activation function."""
    return np.maximum(0, x)


def _softmax(x: np.ndarray) -> np.ndarray:
    """Row-wise softmax for 2D arrays."""
    shifted = x - x.max(axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / exp_x.sum(axis=-1, keepdims=True)


def _xavier_init(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Xavier/Glorot uniform initialization."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)


@dataclasses.dataclass
class GCNLayer:
    """Single GCN message-passing layer.

    Computes: H' = sigma(A_hat @ H @ W + b)
    where A_hat is the normalized adjacency matrix.

    Attributes:
        weight: Weight matrix of shape (in_features, out_features).
        bias: Bias vector of shape (out_features,).
        activation: Whether to apply ReLU activation.
    """

    weight: np.ndarray
    bias: np.ndarray
    activation: bool = True

    @classmethod
    def create(
        cls,
        in_features: int,
        out_features: int,
        activation: bool = True,
        seed: int | None = None,
    ) -> GCNLayer:
        """Factory method to create an initialized GCN layer.

        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension.
            activation: Whether to apply ReLU after linear transform.
            seed: Random seed for weight initialization.

        Returns:
            Initialized GCNLayer.
        """
        rng = np.random.default_rng(seed)
        weight = _xavier_init(in_features, out_features, rng)
        bias = np.zeros(out_features, dtype=np.float32)
        return cls(weight=weight, bias=bias, activation=activation)

    def forward(self, adj_norm: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Forward pass through the GCN layer.

        Args:
            adj_norm: Normalized adjacency matrix (N, N).
            features: Node feature matrix (N, in_features).

        Returns:
            Updated node features (N, out_features).
        """
        # Message passing: aggregate neighbor features
        support = features @ self.weight + self.bias
        output = adj_norm @ support

        if self.activation:
            output = _relu(output)

        return output


@dataclasses.dataclass
class GCNModel:
    """Multi-layer GCN model for node-level tasks.

    Stacks multiple GCN layers with optional dropout simulation
    (via feature masking during training).

    Attributes:
        layers: List of GCN layers.
        dropout_rate: Dropout probability (applied during training only).
    """

    layers: list[GCNLayer]
    dropout_rate: float = 0.5

    @classmethod
    def create(
        cls,
        layer_dims: list[int],
        dropout_rate: float = 0.5,
        seed: int | None = None,
    ) -> GCNModel:
        """Create a multi-layer GCN model.

        Args:
            layer_dims: List of dimensions [input, hidden1, ..., output].
                Must have at least 2 elements.
            dropout_rate: Dropout rate for intermediate layers.
            seed: Random seed for reproducibility.

        Returns:
            Initialized GCNModel.

        Raises:
            ValueError: If fewer than 2 dimensions provided.
        """
        if len(layer_dims) < 2:
            raise ValueError("Need at least input and output dimensions")

        rng = np.random.default_rng(seed)
        layers: list[GCNLayer] = []

        for i in range(len(layer_dims) - 1):
            is_last = i == len(layer_dims) - 2
            layer_seed = int(rng.integers(0, 2**31))
            layers.append(
                GCNLayer.create(
                    in_features=layer_dims[i],
                    out_features=layer_dims[i + 1],
                    activation=not is_last,
                    seed=layer_seed,
                )
            )

        return cls(layers=layers, dropout_rate=dropout_rate)

    def forward(
        self,
        adj_norm: np.ndarray,
        features: np.ndarray,
        training: bool = False,
    ) -> np.ndarray:
        """Forward pass through all GCN layers.

        Args:
            adj_norm: Normalized adjacency matrix (N, N).
            features: Input node features (N, input_dim).
            training: If True, applies dropout between layers.

        Returns:
            Output node embeddings (N, output_dim).
        """
        h = features

        for i, layer in enumerate(self.layers):
            if training and i > 0 and self.dropout_rate > 0:
                mask = (np.random.random(h.shape) > self.dropout_rate).astype(np.float32)
                h = h * mask / (1.0 - self.dropout_rate)

            h = layer.forward(adj_norm, h)

        return h

    def predict(self, adj_norm: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Run inference and return class probabilities.

        Args:
            adj_norm: Normalized adjacency matrix (N, N).
            features: Input node features (N, input_dim).

        Returns:
            Probability matrix (N, num_classes) via softmax.
        """
        logits = self.forward(adj_norm, features, training=False)
        return _softmax(logits)
