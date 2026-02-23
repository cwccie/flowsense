"""Graph Attention Network (GAT) implementation.

Pure numpy implementation of the GAT attention mechanism from
Velickovic et al. (2018). Uses masked self-attention to compute
neighbor-weighted aggregation without requiring the full graph
structure ahead of time.

References:
    - Velickovic et al., "Graph Attention Networks", ICLR 2018
    - NVIDIA, "Graph Neural Networks for Network Flow Analysis", 2024
"""

from __future__ import annotations

import dataclasses

import numpy as np


def _leaky_relu(x: np.ndarray, negative_slope: float = 0.2) -> np.ndarray:
    """Leaky ReLU activation."""
    return np.where(x > 0, x, negative_slope * x)


def _relu(x: np.ndarray) -> np.ndarray:
    """ReLU activation."""
    return np.maximum(0, x)


def _softmax_masked(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise softmax with adjacency mask.

    Sets non-neighbor attention weights to zero.
    """
    # Set masked positions to -inf before softmax
    x = np.where(mask > 0, x, -1e9)
    shifted = x - x.max(axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    exp_x = exp_x * mask
    row_sums = exp_x.sum(axis=-1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    return exp_x / row_sums


def _xavier_init(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Xavier/Glorot uniform initialization."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)


@dataclasses.dataclass
class GATLayer:
    """Single GAT attention layer.

    Computes attention coefficients between connected nodes and
    aggregates neighbor features weighted by attention scores.

    Supports multi-head attention with either concatenation or
    averaging of head outputs.

    Attributes:
        weights: List of weight matrices, one per attention head.
        attn_src: List of source attention vectors, one per head.
        attn_dst: List of destination attention vectors, one per head.
        num_heads: Number of attention heads.
        concat: If True, concatenate heads; if False, average them.
        activation: Whether to apply ReLU after attention.
    """

    weights: list[np.ndarray]
    attn_src: list[np.ndarray]
    attn_dst: list[np.ndarray]
    num_heads: int
    concat: bool = True
    activation: bool = True

    @classmethod
    def create(
        cls,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        concat: bool = True,
        activation: bool = True,
        seed: int | None = None,
    ) -> GATLayer:
        """Factory method to create an initialized GAT layer.

        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension per head.
            num_heads: Number of attention heads.
            concat: Concatenate heads (True) or average (False).
            activation: Apply ReLU after attention aggregation.
            seed: Random seed.

        Returns:
            Initialized GATLayer.
        """
        rng = np.random.default_rng(seed)

        weights = []
        attn_src_list = []
        attn_dst_list = []

        for _ in range(num_heads):
            w = _xavier_init(in_features, out_features, rng)
            a_src = _xavier_init(out_features, 1, rng).flatten()
            a_dst = _xavier_init(out_features, 1, rng).flatten()
            weights.append(w)
            attn_src_list.append(a_src)
            attn_dst_list.append(a_dst)

        return cls(
            weights=weights,
            attn_src=attn_src_list,
            attn_dst=attn_dst_list,
            num_heads=num_heads,
            concat=concat,
            activation=activation,
        )

    @property
    def out_dim(self) -> int:
        """Effective output dimension after head combination."""
        per_head = self.weights[0].shape[1]
        if self.concat:
            return per_head * self.num_heads
        return per_head

    def forward(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Forward pass computing attention-weighted aggregation.

        Args:
            adj: Binary adjacency matrix (N, N) with self-loops.
            features: Node feature matrix (N, in_features).

        Returns:
            Updated node features. Shape depends on concat mode:
                concat=True: (N, out_features * num_heads)
                concat=False: (N, out_features)
        """
        head_outputs: list[np.ndarray] = []

        for k in range(self.num_heads):
            # Linear projection
            h = features @ self.weights[k]  # (N, out_features)

            # Compute attention scores
            attn_src_scores = h @ self.attn_src[k]  # (N,)
            attn_dst_scores = h @ self.attn_dst[k]  # (N,)

            # Broadcast to pairwise attention: e_ij = a_src[i] + a_dst[j]
            n = features.shape[0]
            e = attn_src_scores.reshape(n, 1) + attn_dst_scores.reshape(1, n)

            # Apply LeakyReLU
            e = _leaky_relu(e)

            # Masked softmax using adjacency
            alpha = _softmax_masked(e, adj)

            # Weighted aggregation
            out = alpha @ h  # (N, out_features)
            head_outputs.append(out)

        if self.concat:
            output = np.concatenate(head_outputs, axis=1)
        else:
            output = np.mean(head_outputs, axis=0)

        if self.activation:
            output = _relu(output)

        return output


@dataclasses.dataclass
class GATModel:
    """Multi-layer GAT model for node-level anomaly detection.

    Attributes:
        layers: List of GAT layers.
        dropout_rate: Dropout probability for training.
    """

    layers: list[GATLayer]
    dropout_rate: float = 0.5

    @classmethod
    def create(
        cls,
        in_features: int,
        hidden_dim: int = 32,
        out_features: int = 2,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout_rate: float = 0.5,
        seed: int | None = None,
    ) -> GATModel:
        """Create a multi-layer GAT model.

        Args:
            in_features: Input feature dimension.
            hidden_dim: Hidden dimension per attention head.
            out_features: Final output dimension (e.g., num classes).
            num_heads: Attention heads per layer (except last).
            num_layers: Total number of GAT layers.
            dropout_rate: Dropout rate between layers.
            seed: Random seed.

        Returns:
            Initialized GATModel.
        """
        rng = np.random.default_rng(seed)
        layers: list[GATLayer] = []

        current_dim = in_features
        for i in range(num_layers):
            is_last = i == num_layers - 1
            layer_seed = int(rng.integers(0, 2**31))

            if is_last:
                layers.append(
                    GATLayer.create(
                        in_features=current_dim,
                        out_features=out_features,
                        num_heads=1,
                        concat=False,
                        activation=False,
                        seed=layer_seed,
                    )
                )
            else:
                layers.append(
                    GATLayer.create(
                        in_features=current_dim,
                        out_features=hidden_dim,
                        num_heads=num_heads,
                        concat=True,
                        activation=True,
                        seed=layer_seed,
                    )
                )
                current_dim = hidden_dim * num_heads

        return cls(layers=layers, dropout_rate=dropout_rate)

    def forward(
        self,
        adj: np.ndarray,
        features: np.ndarray,
        training: bool = False,
    ) -> np.ndarray:
        """Forward pass through all GAT layers.

        Args:
            adj: Adjacency matrix with self-loops (N, N).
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

            h = layer.forward(adj, h)

        return h

    def predict(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Run inference and return class probabilities.

        Args:
            adj: Adjacency matrix with self-loops (N, N).
            features: Input node features (N, input_dim).

        Returns:
            Probability matrix (N, num_classes).
        """
        logits = self.forward(adj, features, training=False)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        return exp_l / exp_l.sum(axis=-1, keepdims=True)
