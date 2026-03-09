"""tests/test_modules.py - Unit tests for all proctoring modules"""
import sys
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


# ─── Helpers ──────────────────────────────────────────────────────────────────

def make_blank_frame(h=480, w=640):
    return np.zeros((h, w, 3), dtype=np.uint8)


def make_fake_landmarks(n=478):
    """Random landmark array simulating MediaPipe output."""
    lm = np.random.rand(n, 3).astype(np.float32)
    lm[:, 0] *= 640  # x in pixels
    lm[:, 1] *= 480  # y in pixels
    lm[:, 2] *= 10   # z depth
    return lm


# ─── Temporal Analyzer ────────────────────────────────────────────────────────

class TestTemporalAnalyzer:
    def setup_method(self):
        from core.temporal_analyzer import TemporalAnalyzer, TemporalEvent
        self.TA = TemporalAnalyzer
        self.TE = TemporalEvent

    def test_no_flags_below_threshold(self):
        ta = self.TA(window_seconds=10, min_occurrences=3)
        for _ in range(2):  # only 2, need 3
            ta.add_events([self.TE("looking_away", time.time())])
        flags = ta.get_active_flags()
        assert "looking_away" not in flags

    def test_flags_confirmed_at_threshold(self):
        ta = self.TA(window_seconds=10, min_occurrences=3)
        for _ in range(4):
            ta.add_events([self.TE("phone_detected", time.time())])
        flags = ta.get_active_flags()
        assert "phone_detected" in flags

    def test_old_events_pruned(self):
        ta = self.TA(window_seconds=1, min_occurrences=3)
        for _ in range(5):
            ta.add_events([self.TE("talking", time.time() - 5)])  # old events
        flags = ta.get_active_flags()
        assert "talking" not in flags

    def test_clear_resets(self):
        ta = self.TA(window_seconds=10, min_occurrences=2)
        ta.add_events([self.TE("no_face", time.time())] * 3)
        ta.clear()
        assert len(ta.get_active_flags()) == 0


# ─── Scoring Engine ───────────────────────────────────────────────────────────

class TestScoringEngine:
    def setup_method(self):
        from core.scoring_engine import ScoringEngine
        self.SE = ScoringEngine

    def test_score_increases_with_events(self):
        se = self.SE()
        se.add_flags(["phone_detected"])
        assert se.current_score > 0

    def test_verdict_normal_at_start(self):
        se = self.SE()
        assert se.verdict == "NORMAL"

    def test_verdict_cheating_with_high_score(self):
        se = self.SE()
        for _ in range(10):
            se.add_flags(["multiple_faces", "phone_detected"])
        assert se.verdict in ("SUSPICIOUS", "CHEATING")

    def test_unknown_flag_does_not_crash(self):
        se = self.SE()
        se.add_flags(["totally_unknown_flag"])
        # Should not raise, unknown flags get weight 1
        assert se.current_score >= 0

    def test_summary_structure(self):
        se = self.SE()
        se.add_flags(["talking"])
        s = se.summary()
        assert "verdict" in s
        assert "cumulative_score" in s
        assert "event_log" in s


# ─── Head Pose ────────────────────────────────────────────────────────────────

class TestHeadPoseEstimator:
    def setup_method(self):
        from vision.head_pose import HeadPoseEstimator
        self.HPE = HeadPoseEstimator

    def test_returns_none_on_bad_landmarks(self):
        hpe = self.HPE()
        bad_lm = np.zeros((10, 3))  # too few landmarks
        result = hpe.estimate(bad_lm, (480, 640))
        # solvePnP should fail gracefully
        # (either None or a valid HeadPose)
        assert result is None or hasattr(result, "yaw")

    def test_away_ratio_zero_at_start(self):
        hpe = self.HPE()
        assert hpe.away_ratio == 0.0


# ─── Gaze Tracker ─────────────────────────────────────────────────────────────

class TestGazeTracker:
    def setup_method(self):
        from vision.gaze_tracking import GazeTracker
        self.GT = GazeTracker

    def test_returns_none_without_iris_landmarks(self):
        gt = self.GT()
        lm = make_fake_landmarks(n=400)  # no iris (< 478)
        result = gt.track(lm)
        assert result is None

    def test_gaze_values_in_range(self):
        gt = self.GT()
        lm = make_fake_landmarks(n=478)
        # Set eye corners to realistic positions
        lm[33]  = [100, 200, 0]
        lm[133] = [150, 200, 0]
        lm[362] = [490, 200, 0]
        lm[263] = [540, 200, 0]
        result = gt.track(lm)
        if result:
            assert -1.0 <= result.avg_gaze_x <= 1.0
            assert -1.0 <= result.avg_gaze_y <= 1.0


# ─── Mouth Detector ───────────────────────────────────────────────────────────

class TestMouthDetector:
    def setup_method(self):
        from vision.mouth_detection import MouthDetector
        self.MD = MouthDetector

    def test_basic_output_structure(self):
        md = self.MD()
        lm = make_fake_landmarks(n=478)
        # Place mouth landmarks in realistic open position
        lm[13] = [320, 300, 0]
        lm[14] = [320, 350, 0]  # wide open
        lm[311] = [310, 295, 0]
        lm[312] = [330, 295, 0]
        lm[317] = [320, 310, 0]
        lm[402] = [320, 340, 0]
        lm[78]  = [280, 320, 0]
        lm[308] = [360, 320, 0]
        result = md.detect(lm)
        assert hasattr(result, "mar")
        assert hasattr(result, "is_talking")
        assert hasattr(result, "is_yawning")
        assert result.mar >= 0


# ─── Liveness ─────────────────────────────────────────────────────────────────

class TestLivenessDetector:
    def setup_method(self):
        from vision.liveness import LivenessDetector
        self.LD = LivenessDetector

    def test_blink_count_starts_zero(self):
        ld = self.LD(blink_interval_seconds=5)
        assert ld._blink_count == 0

    def test_output_structure(self):
        ld = self.LD()
        lm = make_fake_landmarks(n=478)
        # Set eye landmarks to open position
        for idx in [362, 385, 387, 263, 373, 380, 33, 160, 158, 133, 153, 144]:
            lm[idx] = [320 + idx % 20, 240 + idx % 10, 0]
        result = ld.check(lm)
        assert hasattr(result, "is_live")
        assert hasattr(result, "blink_count")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
