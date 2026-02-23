"""Build IP communication graphs from flow records.

Constructs a networkx graph where nodes are IP addresses and edges
represent observed communication between them. Node and edge attributes
capture aggregated flow statistics.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np

from flowsense.schema import FlowRecord


@dataclasses.dataclass
class FlowGraph:
    """Container for the IP communication graph and metadata.

    Attributes:
        graph: NetworkX directed graph with IP nodes and flow edges.
        node_features: Numpy array of shape (num_nodes, num_features).
        edge_features: Numpy array of shape (num_edges, num_features).
        node_index: Mapping from IP string to integer index.
        adjacency: Sparse adjacency as (src_indices, dst_indices) arrays.
        flow_count: Total number of flows ingested.
    """

    graph: nx.DiGraph
    node_features: np.ndarray
    edge_features: np.ndarray
    node_index: dict[str, int]
    adjacency: tuple[np.ndarray, np.ndarray]
    flow_count: int

    @property
    def num_nodes(self) -> int:
        """Number of nodes in the graph."""
        return len(self.node_index)

    @property
    def num_edges(self) -> int:
        """Number of edges in the graph."""
        return self.graph.number_of_edges()

    def adjacency_matrix(self) -> np.ndarray:
        """Return dense adjacency matrix."""
        n = self.num_nodes
        adj = np.zeros((n, n), dtype=np.float32)
        src, dst = self.adjacency
        adj[src, dst] = 1.0
        return adj

    def degree_matrix(self) -> np.ndarray:
        """Return diagonal degree matrix."""
        adj = self.adjacency_matrix()
        degrees = adj.sum(axis=1)
        return np.diag(degrees)

    def normalized_adjacency(self) -> np.ndarray:
        """Return D^{-1/2} A D^{-1/2} normalized adjacency.

        Adds self-loops before normalization (standard GCN approach).
        """
        n = self.num_nodes
        adj = self.adjacency_matrix()
        adj = adj + np.eye(n, dtype=np.float32)  # self-loops
        degrees = adj.sum(axis=1)
        d_inv_sqrt = np.zeros_like(degrees)
        nonzero = degrees > 0
        d_inv_sqrt[nonzero] = 1.0 / np.sqrt(degrees[nonzero])
        d_mat = np.diag(d_inv_sqrt)
        return d_mat @ adj @ d_mat


def _aggregate_flows(
    flows: list[FlowRecord],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
]:
    """Aggregate flow records into per-node and per-edge statistics."""
    node_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "connection_count": 0,
            "bytes_sent": 0,
            "bytes_recv": 0,
            "packets_sent": 0,
            "packets_recv": 0,
            "dst_ports": set(),
            "src_ports": set(),
            "protocols": defaultdict(int),
            "peers_out": set(),
            "peers_in": set(),
        }
    )

    edge_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "flow_count": 0,
            "total_bytes": 0,
            "total_packets": 0,
            "durations": [],
            "ports": set(),
            "protocols": set(),
        }
    )

    for flow in flows:
        src = flow.src_ip
        dst = flow.dst_ip

        # Node stats
        node_stats[src]["connection_count"] += 1
        node_stats[src]["bytes_sent"] += flow.bytes_total
        node_stats[src]["packets_sent"] += flow.packets
        node_stats[src]["dst_ports"].add(flow.dst_port)
        node_stats[src]["protocols"][flow.protocol] += 1
        node_stats[src]["peers_out"].add(dst)

        node_stats[dst]["connection_count"] += 1
        node_stats[dst]["bytes_recv"] += flow.bytes_total
        node_stats[dst]["packets_recv"] += flow.packets
        node_stats[dst]["src_ports"].add(flow.src_port)
        node_stats[dst]["protocols"][flow.protocol] += 1
        node_stats[dst]["peers_in"].add(src)

        # Edge stats
        edge_key = (src, dst)
        edge_stats[edge_key]["flow_count"] += 1
        edge_stats[edge_key]["total_bytes"] += flow.bytes_total
        edge_stats[edge_key]["total_packets"] += flow.packets
        edge_stats[edge_key]["durations"].append(flow.duration_ms)
        edge_stats[edge_key]["ports"].add(flow.dst_port)
        edge_stats[edge_key]["protocols"].add(flow.protocol)

    return dict(node_stats), dict(edge_stats)


def _port_entropy(ports: set[int]) -> float:
    """Compute Shannon entropy of a port set.

    Uses uniform distribution over observed ports as a proxy for
    diversity of services accessed.
    """
    n = len(ports)
    if n <= 1:
        return 0.0
    # Uniform distribution entropy
    return float(np.log2(n))


def build_graph(flows: list[FlowRecord]) -> FlowGraph:
    """Build an IP communication graph from flow records.

    Args:
        flows: List of normalized FlowRecord instances.

    Returns:
        FlowGraph with computed node/edge features and adjacency.
    """
    if not flows:
        return FlowGraph(
            graph=nx.DiGraph(),
            node_features=np.zeros((0, 8), dtype=np.float32),
            edge_features=np.zeros((0, 6), dtype=np.float32),
            node_index={},
            adjacency=(np.array([], dtype=np.int64), np.array([], dtype=np.int64)),
            flow_count=0,
        )

    node_stats, edge_stats = _aggregate_flows(flows)

    # Build networkx graph
    g = nx.DiGraph()
    all_ips = sorted(node_stats.keys())
    node_index = {ip: idx for idx, ip in enumerate(all_ips)}

    for ip, stats in node_stats.items():
        g.add_node(
            ip,
            connection_count=stats["connection_count"],
            bytes_sent=stats["bytes_sent"],
            bytes_recv=stats["bytes_recv"],
            fan_out=len(stats["peers_out"]),
            fan_in=len(stats["peers_in"]),
        )

    for (src, dst), stats in edge_stats.items():
        g.add_edge(
            src,
            dst,
            flow_count=stats["flow_count"],
            total_bytes=stats["total_bytes"],
            total_packets=stats["total_packets"],
        )

    # Node features: [conn_count, bytes_sent, bytes_recv, packets_sent,
    #                  packets_recv, port_entropy, fan_out, fan_in]
    node_feat_list: list[list[float]] = []
    for ip in all_ips:
        stats = node_stats[ip]
        all_ports = stats["dst_ports"] | stats["src_ports"]

        node_feat_list.append([
            float(stats["connection_count"]),
            float(stats["bytes_sent"]),
            float(stats["bytes_recv"]),
            float(stats["packets_sent"]),
            float(stats["packets_recv"]),
            _port_entropy(all_ports),
            float(len(stats["peers_out"])),
            float(len(stats["peers_in"])),
        ])

    node_features = np.array(node_feat_list, dtype=np.float32)

    # Edge features: [flow_count, total_bytes, total_packets,
    #                  mean_duration, std_duration, num_ports]
    edge_feat_list: list[list[float]] = []
    src_indices: list[int] = []
    dst_indices: list[int] = []

    for (src, dst), stats in edge_stats.items():
        src_indices.append(node_index[src])
        dst_indices.append(node_index[dst])

        durations = stats["durations"] if stats["durations"] else [0.0]
        mean_dur = float(np.mean(durations))
        std_dur = float(np.std(durations)) if len(durations) > 1 else 0.0

        edge_feat_list.append([
            float(stats["flow_count"]),
            float(stats["total_bytes"]),
            float(stats["total_packets"]),
            mean_dur,
            std_dur,
            float(len(stats["ports"])),
        ])

    edge_features = (
        np.array(edge_feat_list, dtype=np.float32)
        if edge_feat_list
        else np.zeros((0, 6), dtype=np.float32)
    )

    adjacency = (
        np.array(src_indices, dtype=np.int64),
        np.array(dst_indices, dtype=np.int64),
    )

    return FlowGraph(
        graph=g,
        node_features=node_features,
        edge_features=edge_features,
        node_index=node_index,
        adjacency=adjacency,
        flow_count=len(flows),
    )
