"""vision/liveness.py - Anti-spoofing: blink detection + micro-movement tracking"""
import numpy as np
from collections import deque
from dataclasses import dataclass
import time


# MediaPipe Eye landmark indices for EAR
LEFT_EYE_EAR  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_EAR = [33,  160, 158, 133, 153, 144]


@dataclass
class LivenessResult:
    is_live: bool
    blink_detected: bool
    blink_count: int
    micro_movement_score: float
    reason: str = ""


class LivenessDetector:
    """
    Detects whether the face is a real person (not a photo or looped video).
    
    Methods:
    1. Blink detection via Eye Aspect Ratio (EAR)
    2. Micro-movement tracking (nose tip jitter)
    
    A live person must blink at least once within `blink_interval` seconds.
    """

    def __init__(
        self,
        ear_threshold: float = 0.21,
        blink_interval_seconds: int = 20,
        micro_movement_min: float = 0.1,
    ):
        self.ear_threshold = ear_threshold
        self.blink_interval = blink_interval_seconds
        self.micro_movement_min = micro_movement_min

        self._blink_count = 0
        self._last_blink_time = time.time()
        self._last_ear = 1.0
        self._in_blink = False
        self._nose_history: deque = deque(maxlen=30)

    def check(self, landmarks: np.ndarray) -> LivenessResult:
        """
        landmarks: (468+, 3) MediaPipe pixel coords
        """
        ear = self._compute_ear(landmarks)
        blink_now = False

        # Blink: EAR drops below threshold then recovers
        if ear < self.ear_threshold and not self._in_blink:
            self._in_blink = True
        elif ear >= self.ear_threshold and self._in_blink:
            self._in_blink = False
            self._blink_count += 1
            self._last_blink_time = time.time()
            blink_now = True

        # Micro-movement: track nose tip position variance
        nose = landmarks[1, :2].copy()
        self._nose_history.append(nose)
        if len(self._nose_history) >= 10:
            pts = np.array(list(self._nose_history))
            movement = float(np.std(pts))
        else:
            movement = self.micro_movement_min  # assume ok early on

        # Liveness check
        seconds_since_blink = time.time() - self._last_blink_time
        blink_ok = seconds_since_blink < self.blink_interval
        movement_ok = movement >= self.micro_movement_min

        is_live = blink_ok or movement_ok

        reason = ""
        if not blink_ok:
            reason = f"No blink in {seconds_since_blink:.1f}s"
        elif not movement_ok:
            reason = f"Insufficient movement ({movement:.2f})"

        return LivenessResult(
            is_live=is_live,
            blink_detected=blink_now,
            blink_count=self._blink_count,
            micro_movement_score=round(movement, 3),
            reason=reason,
        )

    @staticmethod
    def _compute_ear(landmarks: np.ndarray) -> float:
        def ear(ids):
            p = landmarks[ids, :2]
            v1 = np.linalg.norm(p[1] - p[5])
            v2 = np.linalg.norm(p[2] - p[4])
            h  = np.linalg.norm(p[0] - p[3])
            return (v1 + v2) / (2.0 * h + 1e-6)

        return (ear(LEFT_EYE_EAR) + ear(RIGHT_EYE_EAR)) / 2
