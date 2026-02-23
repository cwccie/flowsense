"""Common flow record schema used across all ingestion formats."""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True, slots=True)
class FlowRecord:
    """Normalized network flow record.

    All ingestion parsers convert to this common schema regardless of
    the original format (NetFlow v5/v9, sFlow, IPFIX).
    """

    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    bytes_total: int
    packets: int
    duration_ms: float
    timestamp: float
    raw: dict[str, Any] = dataclasses.field(default_factory=dict)

    def key(self) -> tuple[str, str, int, int, int]:
        """Return the 5-tuple flow key."""
        return (self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.protocol)

    def reverse_key(self) -> tuple[str, str, int, int, int]:
        """Return the reverse 5-tuple flow key."""
        return (self.dst_ip, self.src_ip, self.dst_port, self.src_port, self.protocol)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowRecord:
        """Deserialize from dictionary."""
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


# Protocol number to name mapping (subset)
PROTOCOL_NAMES: dict[int, str] = {
    1: "ICMP",
    6: "TCP",
    17: "UDP",
    47: "GRE",
    50: "ESP",
    51: "AH",
    58: "ICMPv6",
    89: "OSPF",
    132: "SCTP",
}
