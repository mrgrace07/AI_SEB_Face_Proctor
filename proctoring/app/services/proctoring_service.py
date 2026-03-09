"""app/services/proctoring_service.py - Main orchestration pipeline"""
import cv2
import numpy as np
import time
import base64
import logging
from typing import Optional, Dict, Any

from vision.face_detection import FaceDetector
from vision.face_recognition import FaceRecognizer
from vision.head_pose import HeadPoseEstimator
from vision.gaze_tracking import GazeTracker
from vision.mouth_detection import MouthDetector
from vision.object_detection import ObjectDetector
from vision.liveness import LivenessDetector
from core.temporal_analyzer import TemporalAnalyzer, TemporalEvent
from core.scoring_engine import ScoringEngine

logger = logging.getLogger(__name__)


class ProctoringSession:
    """
    Full proctoring pipeline for a single exam session.
    
    Call:
      1. start(reference_frame)   — enroll the student
      2. process_frame(frame)     — for each new frame → returns FrameResult
      3. end()                    — returns final SessionReport
    """

    def __init__(self, session_id: str, config: Optional[dict] = None):
        self.session_id = session_id
        self.cfg = config or {}
        self._enrolled = False
        self._frame_count = 0
        self._start_time = time.time()

        # Vision modules
        self.face_detector  = FaceDetector(max_faces=4)
        self.face_recognizer = FaceRecognizer(
            similarity_threshold=self.cfg.get("face_similarity_threshold", 0.75)
        )
        self.head_pose      = HeadPoseEstimator(
            yaw_limit=self.cfg.get("yaw_limit", 30),
            pitch_limit=self.cfg.get("pitch_limit", 20),
        )
        self.gaze_tracker   = GazeTracker(
            deviation_limit=self.cfg.get("gaze_deviation_limit", 0.35)
        )
        self.mouth_detector = MouthDetector(
            talking_threshold=self.cfg.get("mar_talking_threshold", 0.45),
            yawn_threshold=self.cfg.get("mar_yawn_threshold", 0.65),
        )
        self.object_detector = ObjectDetector(
            confidence=self.cfg.get("yolo_confidence", 0.45)
        )
        self.liveness_detector = LivenessDetector(
            blink_interval_seconds=self.cfg.get("liveness_blink_interval", 8)
        )

        # Temporal + scoring
        self.temporal = TemporalAnalyzer(
            window_seconds=self.cfg.get("window_seconds", 10),
            min_occurrences=self.cfg.get("min_frames_for_flag", 3),
        )
        self.scorer = ScoringEngine()
        self.previous_flags = set()

    def start(self, frame: np.ndarray) -> dict:
        """Enroll student from reference frame."""
        ok = self.face_recognizer.enroll(frame)
        self._enrolled = ok
        return {
            "session_id": self.session_id,
            "enrolled": ok,
            "message": "Enrollment successful." if ok else "Enrollment failed — no face detected.",
        }

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Run the full pipeline on a single frame.
        Returns structured result with all detections and current score.
        """
        self._frame_count += 1
        ts = time.time()
        h, w = frame.shape[:2]

        raw_events = []
        detections = {}

        # ── 1. Face Detection ──────────────────────────────────────────────
        tracks = self.face_detector.detect(frame)
        face_count = len(tracks)
        detections["face_count"] = face_count

        if face_count == 0:
            raw_events.append(TemporalEvent("no_face", ts, confidence=1.0))
            detections["no_face"] = True
        elif face_count > 1:
            raw_events.append(TemporalEvent("multiple_faces", ts, confidence=1.0))
            detections["multiple_faces"] = True

        primary = tracks[0] if tracks else None

        if primary and primary.landmarks is not None:
            lm = primary.landmarks

            # ── 2. Identity Verification ──────────────────────────────────
            if self._enrolled:
                id_result = self.face_recognizer.verify(frame)
                detections["identity"] = id_result
                if not id_result.get("match", True) and id_result.get("confidence", 1) > 0.3:
                    raw_events.append(TemporalEvent(
                        "identity_mismatch", ts,
                        confidence=1.0 - id_result["similarity"]
                    ))

            # ── 3. Head Pose ───────────────────────────────────────────────
            pose = self.head_pose.estimate(lm, (h, w))
            if pose:
                detections["head_pose"] = {
                    "pitch": pose.pitch,
                    "yaw": pose.yaw,
                    "roll": pose.roll,
                    "looking_away": pose.is_looking_away,
                }
                if pose.is_looking_away:
                    raw_events.append(TemporalEvent("looking_away", ts, confidence=0.8))

            # ── 4. Gaze ────────────────────────────────────────────────────
            gaze = self.gaze_tracker.track(lm)
            if gaze:
                detections["gaze"] = {
                    "avg_x": gaze.avg_gaze_x,
                    "avg_y": gaze.avg_gaze_y,
                    "off_screen": gaze.is_off_screen,
                }
                # Gaze + head pose together = stronger signal
                if gaze.is_off_screen and pose and pose.is_looking_away:
                    raw_events.append(TemporalEvent("looking_away", ts, confidence=1.0))

            # ── 5. Mouth ───────────────────────────────────────────────────
            mouth = self.mouth_detector.detect(lm)
            detections["mouth"] = {
                "mar": mouth.mar,
                "talking": mouth.is_talking,
                "yawning": mouth.is_yawning,
            }
            if mouth.is_talking:
                raw_events.append(TemporalEvent("talking", ts, confidence=0.85))

            # ── 6. Liveness ────────────────────────────────────────────────
            liveness = self.liveness_detector.check(lm)
            detections["liveness"] = {
                "is_live": liveness.is_live,
                "blinks": liveness.blink_count,
                "movement": liveness.micro_movement_score,
            }
            if not liveness.is_live:
                raw_events.append(TemporalEvent("liveness_fail", ts, confidence=0.9))

        # ── 7. Object Detection ────────────────────────────────────────────
        obj = self.object_detector.detect(frame)
        detections["objects"] = {
            "phones": len(obj.phones),
            "persons": len(obj.persons),
            "earphones": len(obj.earphones),
        }
        if obj.phone_detected:
            raw_events.append(TemporalEvent("phone_detected", ts, confidence=0.9))
        if obj.earphone_detected:
            raw_events.append(TemporalEvent("earphone_detected", ts, confidence=0.8))
        if obj.extra_person_detected:
            raw_events.append(TemporalEvent("multiple_faces", ts, confidence=0.9))

        # ── 8. Temporal Smoothing & Scoring ────────────────────────────────


        self.temporal.add_events(raw_events)
        confirmed_flags = self.temporal.get_active_flags()
        # 🔥 Get events from current frame only
        current_frame_flags = [e.event_type for e in raw_events]

        current_frame_flags = [e.event_type for e in raw_events]
        filtered_flags = []
        for f in confirmed_flags:
            if f == "talking":
                filtered_flags.append(f)
            elif f in current_frame_flags:
                filtered_flags.append(f)
        confirmed_flags = filtered_flags
        current_flags = set(confirmed_flags)
        # Only take NEW flags (avoid repeated scoring)
        new_flags = current_flags - self.previous_flags
        score = self.scorer.add_flags(list(new_flags))
        # Update memory
        self.previous_flags = current_flags




        return {
            "session_id": self.session_id,
            "frame_id": self._frame_count,
            "timestamp": ts,
            "detections": detections,
            "raw_event_count": len(raw_events),
            "confirmed_flags": confirmed_flags,
            "suspicion_score": score,
            "verdict": self.scorer.verdict,
        }

    def end(self) -> dict:
        """End session and generate final report."""
        report = self.scorer.summary()
        report["session_id"] = self.session_id
        report["total_frames_processed"] = self._frame_count
        report["temporal_summary"] = self.temporal.get_confirmed_events()
        self.face_detector.release()
        return report


# ── Session Registry ───────────────────────────────────────────────────────────
_sessions: Dict[str, ProctoringSession] = {}


def create_session(session_id: str, config: Optional[dict] = None) -> ProctoringSession:
    session = ProctoringSession(session_id, config)
    _sessions[session_id] = session
    return session


def get_session(session_id: str) -> Optional[ProctoringSession]:
    return _sessions.get(session_id)


def remove_session(session_id: str):
    _sessions.pop(session_id, None)
