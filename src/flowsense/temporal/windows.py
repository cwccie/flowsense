"""Time-windowed graph snapshot generation.

Splits a stream of flow records into fixed-duration time windows
and builds independent FlowGraph instances for each window. This
enables temporal comparison of network topology and behavior.
"""

from __future__ import annotations

import dataclasses

from flowsense.graph.builder import FlowGraph, build_graph
from flowsense.schema import FlowRecord


@dataclasses.dataclass(frozen=True)
class TimeWindow:
    """A time-bounded slice of network flows.

    Attributes:
        start: Window start timestamp (seconds).
        end: Window end timestamp (seconds).
        flows: Flow records within this window.
        graph: FlowGraph built from window flows.
    """

    start: float
    end: float
    flows: list[FlowRecord]
    graph: FlowGraph

    @property
    def duration_seconds(self) -> float:
        """Window duration in seconds."""
        return self.end - self.start

    @property
    def flow_count(self) -> int:
        """Number of flows in this window."""
        return len(self.flows)


def create_windows(
    flows: list[FlowRecord],
    window_seconds: float = 300.0,
    slide_seconds: float | None = None,
) -> list[TimeWindow]:
    """Partition flows into time windows and build per-window graphs.

    Args:
        flows: List of flow records, need not be sorted.
        window_seconds: Duration of each window in seconds.
        slide_seconds: Slide step for overlapping windows. If None,
            uses window_seconds (non-overlapping).

    Returns:
        List of TimeWindow instances, sorted by start time.
        Empty windows (no flows) are omitted.
    """
    if not flows:
        return []

    if slide_seconds is None:
        slide_seconds = window_seconds

    sorted_flows = sorted(flows, key=lambda f: f.timestamp)
    min_ts = sorted_flows[0].timestamp
    max_ts = sorted_flows[-1].timestamp

    windows: list[TimeWindow] = []
    window_start = min_ts

    while window_start <= max_ts:
        window_end = window_start + window_seconds
        window_flows = [
            f for f in sorted_flows if window_start <= f.timestamp < window_end
        ]

        if window_flows:
            graph = build_graph(window_flows)
            windows.append(
                TimeWindow(
                    start=window_start,
                    end=window_end,
                    flows=window_flows,
                    graph=graph,
                )
            )

        window_start += slide_seconds

    return windows
