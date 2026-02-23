"""Attack pattern detection from network flow graphs."""

from flowsense.detection.patterns import (
    AttackPattern,
    DetectionResult,
    detect_all,
    detect_ddos,
    detect_exfiltration,
    detect_lateral_movement,
    detect_port_scan,
)

__all__ = [
    "AttackPattern",
    "DetectionResult",
    "detect_ddos",
    "detect_port_scan",
    "detect_lateral_movement",
    "detect_exfiltration",
    "detect_all",
]
