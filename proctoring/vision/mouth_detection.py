"""vision/mouth_detection.py - Mouth Aspect Ratio based talking/yawning detection"""
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional


# MediaPipe mouth landmark indices
# Outer lips: top-bottom pairs for MAR calculation
MOUTH_TOP    = [13, 14]        # upper lip inner
MOUTH_BOTTOM = [17, 18]        # lower lip inner  
MOUTH_LEFT   = 78
MOUTH_RIGHT  = 308

# More precise MAR landmarks
MAR_VERTICAL   = [(13, 14), (312, 311), (317, 402)]   # vertical pairs
MAR_HORIZONTAL = (78, 308)                              # width


@dataclass
class MouthResult:
    mar: float
    is_talking: bool
    is_yawning: bool
    motion_score: float   # variance of recent MARs (detects repetitive motion)


class MouthDetector:
    """
    Computes Mouth Aspect Ratio (MAR) and uses temporal motion analysis
    to distinguish:
      - Talking: repeated rapid open/close cycles
      - Yawning: single slow wide opening
      - Neutral: closed or slightly open
    """

    def __init__(
        self,
        talking_threshold: float = 0.18,
        yawn_threshold: float = 0.28,
        talking_min_frames: int = 3,
        history_size: int = 30,
    ):
        self.talking_threshold = talking_threshold
        self.yawn_threshold = yawn_threshold
        self.talking_min_frames = talking_min_frames
        self._mar_history: deque = deque(maxlen=history_size)
        self._open_frames = 0

    def detect(self, landmarks: np.ndarray) -> MouthResult:
        """
        landmarks: (468+, 3) MediaPipe pixel coords
        """
        mar = self._compute_mar(landmarks)
        print(f"MAR: {mar:.3f}")
        self._mar_history.append(mar)

        motion_score = float(np.var(list(self._mar_history))) if len(self._mar_history) > 5 else 0.0

        if mar > self.talking_threshold:
            self._open_frames += 1
        else:
            self._open_frames = max(0, self._open_frames - 1)

        # Yawning: single sustained wide opening with low motion variance (slow)
        is_yawning = (
            mar > self.yawn_threshold and
            motion_score < 0.002
        )

        # Talking: repeated motion + enough open frames
        # 🔥 Improved talking logic (more practical)
        # 🔥 Calibrated for real webcam behavior
        is_talking = (
    mar > self.talking_threshold and
    not is_yawning
)

        return MouthResult(
            mar=round(mar, 4),
            is_talking=is_talking,
            is_yawning=is_yawning,
            motion_score=round(motion_score, 6),
        )

    @staticmethod
    def _compute_mar(landmarks: np.ndarray) -> float:
        """Compute Mouth Aspect Ratio."""
        # Vertical distances
        v1 = np.linalg.norm(landmarks[13, :2] - landmarks[14, :2])
        v2 = np.linalg.norm(landmarks[312, :2] - landmarks[311, :2])
        v3 = np.linalg.norm(landmarks[317, :2] - landmarks[402, :2])

        # Horizontal distance
        h = np.linalg.norm(landmarks[78, :2] - landmarks[308, :2])

        mar = (v1 + v2 + v3) / (3.0 * h + 1e-6)
        return float(mar)
