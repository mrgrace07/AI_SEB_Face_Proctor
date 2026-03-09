"""core/temporal_analyzer.py - Sliding window temporal analysis to reduce false positives"""
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class TemporalEvent:
    event_type: str
    timestamp: float
    value: Any = None
    confidence: float = 1.0


class TemporalAnalyzer:
    """
    Maintains a sliding time window and smooths raw detections.
    
    Only flags an event if it appears in >= `min_occurrences` frames
    within the window. This eliminates transient false positives.
    
    Example:
      A single frame with a "phone" detection won't trigger an alert.
      3+ frames within 10 seconds will.
    """

    def __init__(
        self,
        window_seconds: float = 10.0,
        min_occurrences: int = 3,
    ):
        self.window_seconds = window_seconds
        self.min_occurrences = min_occurrences
        self._events: deque = deque()

    def add_events(self, events: List[TemporalEvent]):
        """Add new events for this frame."""
        now = time.time()
        for e in events:
            self._events.append(e)
        self._prune(now)

    def _prune(self, now: float):
        cutoff = now - self.window_seconds
        while self._events and self._events[0].timestamp < cutoff:
            self._events.popleft()

    def get_confirmed_events(self) -> Dict[str, dict]:
        """
        Returns events that exceed the occurrence threshold in the window.
        
        Returns:
            dict of event_type → {count, confidence, is_confirmed}
        """
        now = time.time()
        self._prune(now)

        counts: Dict[str, List[float]] = {}
        for e in self._events:
            counts.setdefault(e.event_type, []).append(e.confidence)

        confirmed = {}
        for etype, confs in counts.items():
            n = len(confs)
            avg_conf = sum(confs) / n
            confirmed[etype] = {
                "count": n,
                "avg_confidence": round(avg_conf, 3),
                "is_confirmed": n >= self.min_occurrences,
            }
        return confirmed

    def get_active_flags(self) -> List[str]:
        """Return only confirmed event types."""
        return [
            etype
            for etype, info in self.get_confirmed_events().items()
            if info["is_confirmed"]
        ]

    def clear(self):
        self._events.clear()
