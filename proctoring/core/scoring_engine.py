"""core/scoring_engine.py - Weighted scoring and decision engine"""
from dataclasses import dataclass, field
from typing import List, Dict
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class ScoringEvent:
    event_type: str
    points: float
    timestamp: float = field(default_factory=time.time)
    description: str = ""


# Default weight table — can be overridden via config
DEFAULT_WEIGHTS = {
    "looking_away":       2,
    "talking":            3,
    "yawning":            0,    # not suspicious
    "phone_detected":     5,
    "earphone_detected":  3,
    "multiple_faces":     10,
    "no_face":            4,
    "identity_mismatch":  10,
    "liveness_fail":      8,
}

DEFAULT_LEVELS = {
    "normal":    10,
    "suspicious": 25,
    "cheating":   50,
}


class ScoringEngine:
    """
    Accumulates weighted suspicion score over the session.
    Applies time-decay so old events fade over time.
    """

    def __init__(
        self,
        weights: Dict[str, float] = None,
        levels: Dict[str, float] = None,
        decay_half_life_seconds: float = 120,
    ):
        self.weights = weights or DEFAULT_WEIGHTS
        self.levels  = levels  or DEFAULT_LEVELS
        self.decay_half_life = decay_half_life_seconds

        self._events: List[ScoringEvent] = []
        self._session_start = time.time()

    def add_flags(self, flags: List[str]) -> float:
        """
        Accept a list of confirmed event types, score them,
        and return current cumulative score.
        """
        now = time.time()
        for flag in flags:
            pts = self.weights.get(flag, 1)
            if pts > 0:
                self._events.append(ScoringEvent(
                    event_type=flag,
                    points=pts,
                    timestamp=now,
                    description=f"Detected: {flag}",
                ))
                logger.debug(f"[Score] +{pts} for {flag}")
        return self.current_score

    @property
    def current_score(self) -> float:
        """Time-decayed cumulative score."""
        now = time.time()
        import math
        total = 0.0
        for e in self._events:
            age = now - e.timestamp
            decay = math.exp(-age * math.log(2) / self.decay_half_life)
            total += e.points * decay
        return round(total, 2)

    @property
    def verdict(self) -> str:
        score = self.current_score
        if score >= self.levels["cheating"]:
            return "CHEATING"
        elif score >= self.levels["suspicious"]:
            return "SUSPICIOUS"
        return "NORMAL"

    def get_event_log(self) -> List[dict]:
        return [
            {
                "event_type": e.event_type,
                "points": e.points,
                "timestamp": e.timestamp,
                "description": e.description,
            }
            for e in self._events
        ]

    def summary(self) -> dict:
        return {
            "session_duration_seconds": round(time.time() - self._session_start, 1),
            "cumulative_score": self.current_score,
            "verdict": self.verdict,
            "total_events": len(self._events),
            "event_log": self.get_event_log(),
        }
