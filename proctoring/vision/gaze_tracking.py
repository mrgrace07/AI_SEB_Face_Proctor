"""vision/gaze_tracking.py - Eye gaze direction via MediaPipe iris landmarks"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


# MediaPipe iris landmark indices (with refine_landmarks=True)
# Left eye: 468-472, Right eye: 473-477
LEFT_IRIS   = [468, 469, 470, 471, 472]
RIGHT_IRIS  = [473, 474, 475, 476, 477]

# Eye corners
LEFT_EYE_CORNERS  = [33, 133]    # inner, outer
RIGHT_EYE_CORNERS = [362, 263]


@dataclass
class GazeResult:
    left_gaze_x: float     # -1 (left) to +1 (right)
    left_gaze_y: float     # -1 (up)   to +1 (down)
    right_gaze_x: float
    right_gaze_y: float
    avg_gaze_x: float
    avg_gaze_y: float
    is_off_screen: bool


class GazeTracker:
    """
    Estimates gaze direction by computing iris center position
    relative to the eye bounding box.
    
    Gaze values:
      0.0 = centered
      ±1.0 = at the edge of the eye
    """

    def __init__(self, deviation_limit: float = 0.35):
        self.deviation_limit = deviation_limit

    def track(self, landmarks: np.ndarray) -> Optional[GazeResult]:
        """
        landmarks: (468+, 3) array of pixel coords from MediaPipe FaceMesh
                   with refine_landmarks=True  (gives indices 468-477)
        """
        if landmarks.shape[0] < 478:
            return None

        left_gx, left_gy   = self._iris_gaze(landmarks, LEFT_IRIS,  LEFT_EYE_CORNERS)
        right_gx, right_gy = self._iris_gaze(landmarks, RIGHT_IRIS, RIGHT_EYE_CORNERS)

        avg_x = (left_gx + right_gx) / 2
        avg_y = (left_gy + right_gy) / 2

        is_off = abs(avg_x) > self.deviation_limit or abs(avg_y) > self.deviation_limit

        return GazeResult(
            left_gaze_x=round(left_gx, 3),
            left_gaze_y=round(left_gy, 3),
            right_gaze_x=round(right_gx, 3),
            right_gaze_y=round(right_gy, 3),
            avg_gaze_x=round(avg_x, 3),
            avg_gaze_y=round(avg_y, 3),
            is_off_screen=is_off,
        )

    @staticmethod
    def _iris_gaze(
        landmarks: np.ndarray,
        iris_ids: list,
        corner_ids: list,
    ) -> tuple:
        iris_pts  = landmarks[iris_ids, :2]
        iris_cx   = iris_pts[:, 0].mean()
        iris_cy   = iris_pts[:, 1].mean()

        c1 = landmarks[corner_ids[0], :2]
        c2 = landmarks[corner_ids[1], :2]

        eye_cx = (c1[0] + c2[0]) / 2
        eye_w  = abs(c2[0] - c1[0]) + 1e-6

        # Vertical: use approx eye height from nearest pts
        eye_cy = (c1[1] + c2[1]) / 2
        eye_h  = eye_w * 0.4 + 1e-6   # rough aspect ratio

        gaze_x = (iris_cx - eye_cx) / (eye_w / 2)
        gaze_y = (iris_cy - eye_cy) / (eye_h / 2)

        return float(np.clip(gaze_x, -1, 1)), float(np.clip(gaze_y, -1, 1))
