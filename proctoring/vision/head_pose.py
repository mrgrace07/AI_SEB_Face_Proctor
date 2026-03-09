"""vision/head_pose.py - Head pose estimation using facial landmarks + solvePnP"""
import cv2
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass


# Canonical 3D face model points (nose, chin, eye corners, mouth corners)
MODEL_POINTS_3D = np.array([
    (0.0,    0.0,    0.0),     # Nose tip
    (0.0,   -330.0, -65.0),   # Chin
    (-225.0,  170.0,-135.0),  # Left eye left corner
    (225.0,  170.0,-135.0),   # Right eye right corner
    (-150.0,-150.0,-125.0),   # Left mouth corner
    (150.0, -150.0,-125.0),   # Right mouth corner
], dtype=np.float64)

# MediaPipe landmark indices for above points
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


@dataclass
class HeadPose:
    pitch: float    # up/down  (degrees)
    yaw: float      # left/right (degrees)
    roll: float     # tilt (degrees)
    is_looking_away: bool
    confidence: float = 1.0


class HeadPoseEstimator:
    """
    Estimates pitch, yaw, roll from MediaPipe 468-landmark array via solvePnP.
    Tracks cumulative time spent looking away.
    """

    def __init__(self, yaw_limit=30, pitch_limit=20, roll_limit=20):
        self.yaw_limit = yaw_limit
        self.pitch_limit = pitch_limit
        self.roll_limit = roll_limit
        self._away_frames = 0
        self._total_frames = 0

    def estimate(
        self,
        landmarks: np.ndarray,      # shape (468, 3) in pixel coords
        frame_shape: Tuple[int, int],
    ) -> Optional[HeadPose]:
        """
        landmarks: MediaPipe landmark array with pixel coords
        frame_shape: (height, width)
        """
        h, w = frame_shape
        focal = w
        cam_matrix = np.array([
            [focal, 0, w / 2],
            [0, focal, h / 2],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        img_points = np.array(
            [landmarks[idx, :2] for idx in LANDMARK_IDS],
            dtype=np.float64,
        )

        success, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS_3D,
            img_points,
            cam_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None

        rmat, _ = cv2.Rodrigues(rvec)
        proj_matrix = np.hstack([rmat, tvec])
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj_matrix)

        pitch = float(euler[0, 0])
        yaw   = float(euler[1, 0])
        roll  = float(euler[2, 0])

        # Normalize to [-180, 180]
        pitch = (pitch + 180) % 360 - 180
        yaw   = (yaw   + 180) % 360 - 180
        roll  = (roll  + 180) % 360 - 180

        # 🔥 Improved logic: focus mainly on yaw (horizontal look)
        yaw_threshold = max(self.yaw_limit, 45)  # enforce minimum tolerance

        # Ignore pitch/roll noise for now (they are unstable)
        is_away = abs(yaw) > yaw_threshold

        self._total_frames += 1
        if is_away:
            self._away_frames += 1

        return HeadPose(
            pitch=round(pitch, 2),
            yaw=round(yaw, 2),
            roll=round(roll, 2),
            is_looking_away=is_away,
        )

    @property
    def away_ratio(self) -> float:
        """Fraction of frames where user was looking away."""
        if self._total_frames == 0:
            return 0.0
        return self._away_frames / self._total_frames

    def reset_stats(self):
        self._away_frames = 0
        self._total_frames = 0
