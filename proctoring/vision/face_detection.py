"""vision/face_detection.py - Face detection and tracking using MediaPipe"""
import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import time


@dataclass
class FaceTrack:
    track_id: int
    bbox: Tuple[int, int, int, int]   # x, y, w, h
    landmarks: Optional[np.ndarray]   # 468 x 3
    confidence: float
    last_seen: float = field(default_factory=time.time)
    frames_missing: int = 0


class FaceDetector:
    """
    MediaPipe-based face detector with lightweight tracking.
    Assigns persistent IDs to faces across frames and handles
    temporary disappearances gracefully.
    """

    def __init__(self, max_faces: int = 4, min_detection_confidence: float = 0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            refine_landmarks=True,       # enables iris landmarks
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        self._tracks: List[FaceTrack] = []
        self._next_id = 0
        self._max_missing_frames = 10   # keep track alive for N frames

    def detect(self, frame: np.ndarray) -> List[FaceTrack]:
        """
        Process a BGR frame and return updated face tracks.
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        detected_bboxes = []
        detected_landmarks = []

        if results.multi_face_landmarks:
            for face_lm in results.multi_face_landmarks:
                lm_array = np.array(
                    [[lm.x * w, lm.y * h, lm.z * w] for lm in face_lm.landmark],
                    dtype=np.float32,
                )
                xs = lm_array[:, 0]
                ys = lm_array[:, 1]
                x1, y1 = int(xs.min()), int(ys.min())
                x2, y2 = int(xs.max()), int(ys.max())
                bbox = (x1, y1, x2 - x1, y2 - y1)
                detected_bboxes.append(bbox)
                detected_landmarks.append(lm_array)

        # --- Simple IoU-based tracking ---
        matched_existing = set()
        new_tracks = []

        for bbox, lm in zip(detected_bboxes, detected_landmarks):
            best_iou = 0.35          # minimum IoU to match
            best_idx = None
            for i, track in enumerate(self._tracks):
                if i in matched_existing:
                    continue
                iou = self._iou(bbox, track.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_idx is not None:
                matched_existing.add(best_idx)
                t = self._tracks[best_idx]
                t.bbox = bbox
                t.landmarks = lm
                t.confidence = best_iou
                t.last_seen = time.time()
                t.frames_missing = 0
                new_tracks.append(t)
            else:
                # New face
                new_tracks.append(FaceTrack(
                    track_id=self._next_id,
                    bbox=bbox,
                    landmarks=lm,
                    confidence=1.0,
                ))
                self._next_id += 1

        # Carry over unmatched tracks briefly (handles occlusion)
        for i, track in enumerate(self._tracks):
            if i not in matched_existing:
                track.frames_missing += 1
                if track.frames_missing <= self._max_missing_frames:
                    new_tracks.append(track)

        self._tracks = new_tracks
        return [t for t in self._tracks if t.frames_missing == 0]

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix = max(ax, bx)
        iy = max(ay, by)
        ix2 = min(ax + aw, bx + bw)
        iy2 = min(ay + ah, by + bh)
        if ix2 <= ix or iy2 <= iy:
            return 0.0
        inter = (ix2 - ix) * (iy2 - iy)
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def count_faces(self) -> int:
        return len([t for t in self._tracks if t.frames_missing == 0])

    def release(self):
        self.face_mesh.close()
