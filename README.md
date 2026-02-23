# FlowSense

GNN-based NetFlow anomaly detector extending [NVIDIA 2024 research](https://developer.nvidia.com/blog/detecting-network-threats-with-graph-neural-networks/) on graph neural networks for network threat detection.

FlowSense ingests NetFlow v5/v9, sFlow, and IPFIX records, constructs IP communication graphs, and applies Graph Convolutional Networks (GCN) and Graph Attention Networks (GAT) to detect network anomalies including DDoS attacks, port scans, lateral movement, and data exfiltration.

## Architecture

```
                         FlowSense Pipeline
  ======================================================================

  +------------------+     +-------------------+     +------------------+
  |  Flow Ingestion  |     | Graph Constructor |     |   GNN Models     |
  |                  |     |                   |     |                  |
  |  NetFlow v5  ----+-+   |  IP Nodes         |     |  GCN Layers      |
  |  NetFlow v9  ----+-+-->|  + conn count     +---->|  + message pass  |
  |  sFlow       ----+-+   |  + byte volume    |     |  + aggregation   |
  |  IPFIX       ----+-+   |  + port entropy   |     |                  |
  |                  |     |  + protocol dist   |     |  GAT Layers      |
  |  Common Schema   |     |                   |     |  + attention      |
  |  (FlowRecord)    |     |  Flow Edges       |     |  + multi-head    |
  +------------------+     |  + flow count     |     +--------+---------+
                           |  + total bytes    |              |
                           |  + duration stats |              v
                           +-------------------+     +------------------+
                                                     | Anomaly Scoring  |
  +------------------+     +-------------------+     |                  |
  | Temporal Analysis|     | Attack Detection  |<----+ Node classify    |
  |                  |     |                   |     | Graph scoring    |
  |  Time windows ---+---->|  DDoS (fan-in)    |     | Reconstruction   |
  |  Topology diff   |     |  Port scan        |     +------------------+
  |  Volume baseline |     |  Lateral movement |
  |  Change scoring  |     |  Exfiltration     |     +------------------+
  +------------------+     +--------+----------+     | Dashboard Export |
                                    |                |                  |
                                    +--------------->|  Grafana JSON    |
                                                     |  Alert rules     |
                                                     |  Flow statistics |
                                                     +------------------+
```

## Features

- **Flow Ingestion** -- Parse NetFlow v5/v9, sFlow, and IPFIX records into a normalized schema with source/destination IP, ports, protocol, bytes, packets, and duration.
- **Graph Construction** -- Build IP communication graphs using NetworkX. Node features include connection count, byte volume, port entropy, and protocol distribution. Edge features capture flow count, total bytes, and duration statistics.
- **GNN Models** -- Pure NumPy implementations of GCN (Kipf & Welling 2017) and GAT (Velickovic et al. 2018) message-passing layers. Supports node classification and graph-level anomaly scoring.
- **Temporal Analysis** -- Time-windowed graph snapshots with topology change detection, new connection identification, and volume anomaly detection across windows.
- **Attack Detection** -- Pattern signatures for DDoS (high fan-in), port scan (high fan-out), lateral movement (new internal connections), and exfiltration (unusual outbound volume).
- **Dashboard Export** -- Grafana-compatible JSON dashboards with panels for flow volume, protocol distribution, top talkers, detection results, and network topology.

## Installation

```bash
pip install flowsense
```

From source:

```bash
git clone https://github.com/cwccie/flowsense.git
cd flowsense
pip install -e ".[dev]"
```

## CLI Usage

```bash
# Ingest and normalize flow records
flowsense ingest flows.json --format netflow_v5 --stats

# Run full anomaly detection pipeline
flowsense detect flows.json --model gcn --threshold 2.0

# Train a model on labeled data
flowsense train labeled_flows.json --model gat --epochs 100

# Generate Grafana dashboard
flowsense dashboard flows.json --output dashboard.json --title "My Network"
```

## Docker Compose

```bash
# Place flow data in a mounted volume, then:
docker compose up
```

Services:
- **flow-collector** -- Ingests and normalizes flow records
- **detection-engine** -- Runs GNN anomaly detection
- **grafana** -- Visualization dashboard on port 3000

## Input Format

FlowSense accepts JSON files containing flow records. Each record should include:

```json
{
  "src_addr": "192.168.1.10",
  "dst_addr": "10.0.0.1",
  "src_port": 45000,
  "dst_port": 80,
  "protocol": 6,
  "bytes": 1500,
  "packets": 10,
  "duration_ms": 100,
  "timestamp": 1708000000
}
```

The parser auto-detects format (NetFlow v5/v9, sFlow, IPFIX) based on field names, or you can specify explicitly with `--format`.

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest -v

# Lint
ruff check src/ tests/
```

## References

- NVIDIA, "Detecting Network Threats with Graph Neural Networks", 2024
- Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks", ICLR 2017
- Velickovic et al., "Graph Attention Networks", ICLR 2018

## License

MIT License. Copyright (c) 2026 Corey Wade.
