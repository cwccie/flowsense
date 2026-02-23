"""Tests for the CLI interface."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from click.testing import CliRunner

from flowsense.cli.main import cli


def _write_test_flows(path: str) -> None:
    """Write sample flows to a JSON file for CLI testing."""
    flows = [
        {
            "src_addr": "192.168.1.10",
            "dst_addr": "10.0.0.1",
            "src_port": 45000,
            "dst_port": 80,
            "protocol": 6,
            "bytes": 1500,
            "packets": 10,
            "duration_ms": 100,
            "timestamp": 1000,
        },
        {
            "src_addr": "192.168.1.10",
            "dst_addr": "10.0.0.2",
            "src_port": 45001,
            "dst_port": 443,
            "protocol": 6,
            "bytes": 3000,
            "packets": 20,
            "duration_ms": 200,
            "timestamp": 1001,
        },
    ]
    Path(path).write_text(json.dumps(flows))


def test_cli_version() -> None:
    """CLI --version prints version string."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "flowsense" in result.output


def test_cli_help() -> None:
    """CLI --help shows available commands."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "detect" in result.output
    assert "train" in result.output
    assert "dashboard" in result.output


def test_cli_ingest() -> None:
    """CLI ingest command parses and outputs flows."""
    runner = CliRunner()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        _write_test_flows(f.name)
        result = runner.invoke(cli, ["ingest", f.name])
        Path(f.name).unlink()
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["flow_count"] == 2


def test_cli_ingest_with_stats() -> None:
    """CLI ingest --stats includes statistics."""
    runner = CliRunner()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        _write_test_flows(f.name)
        result = runner.invoke(cli, ["ingest", f.name, "--stats"])
        Path(f.name).unlink()
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "statistics" in data


def test_cli_detect() -> None:
    """CLI detect command runs detection pipeline."""
    runner = CliRunner()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        _write_test_flows(f.name)
        result = runner.invoke(cli, ["detect", f.name])
        Path(f.name).unlink()
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "summary" in data
    assert "nodes" in data


def test_cli_dashboard() -> None:
    """CLI dashboard command generates dashboard JSON."""
    runner = CliRunner()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        _write_test_flows(f.name)
        result = runner.invoke(cli, ["dashboard", f.name])
        Path(f.name).unlink()
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "dashboard" in data
