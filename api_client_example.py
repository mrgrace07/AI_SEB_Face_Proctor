"""examples/api_client_example.py
Demonstrates how to use the proctoring API end-to-end.
Replace frame captures with real webcam frames in production.
"""
import base64
import json
import time
import cv2
import numpy as np
import requests

BASE_URL = "http://localhost:8000/api/v1"
SESSION_ID = f"exam-student-{int(time.time())}"


def frame_to_b64(frame: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


def main():
    cap = cv2.VideoCapture(0)
    ret, ref_frame = cap.read()
    assert ret, "Cannot access camera"

    # 1. Start session + enroll
    print("Starting session...")
    resp = requests.post(f"{BASE_URL}/start-session", json={
        "session_id": SESSION_ID,
        "reference_image_b64": frame_to_b64(ref_frame),
        "config": {
            "yaw_limit": 30,
            "window_seconds": 10,
        }
    })
    print(json.dumps(resp.json(), indent=2))

    # 2. Process frames (simulate 20 frames at 3 FPS)
    for i in range(20):
        ret, frame = cap.read()
        if not ret:
            break

        resp = requests.post(f"{BASE_URL}/process-frame", json={
            "session_id": SESSION_ID,
            "frame_b64": frame_to_b64(frame),
        })
        data = resp.json()
        print(f"\n[Frame {i+1}] Verdict: {data['verdict']}  Score: {data['suspicion_score']}")
        if data["confirmed_flags"]:
            print(f"  ⚠ Flags: {data['confirmed_flags']}")
        time.sleep(1.0 / 3)

    # 3. End session + get report
    print("\n--- Ending session ---")
    resp = requests.post(f"{BASE_URL}/end-session", json={"session_id": SESSION_ID})
    report = resp.json()
    print(json.dumps(report, indent=2))

    cap.release()


# ─── Sample API Response (for reference) ──────────────────────────────────────
SAMPLE_PROCESS_FRAME_RESPONSE = {
    "session_id": "exam-student-1700000000",
    "frame_id": 7,
    "timestamp": 1700000042.3,
    "detections": {
        "face_count": 1,
        "identity": {"match": True, "similarity": 0.91, "confidence": 0.91},
        "head_pose": {"pitch": -4.2, "yaw": 8.1, "roll": 2.3, "looking_away": False},
        "gaze": {"avg_x": 0.12, "avg_y": 0.05, "off_screen": False},
        "mouth": {"mar": 0.18, "talking": False, "yawning": False},
        "liveness": {"is_live": True, "blinks": 3, "movement": 1.42},
        "objects": {"phones": 0, "persons": 1, "earphones": 0}
    },
    "raw_event_count": 0,
    "confirmed_flags": [],
    "suspicion_score": 0.0,
    "verdict": "NORMAL"
}

SAMPLE_SUSPICIOUS_RESPONSE = {
    "session_id": "exam-student-1700000000",
    "frame_id": 15,
    "timestamp": 1700000060.1,
    "detections": {
        "face_count": 1,
        "identity": {"match": True, "similarity": 0.88, "confidence": 0.88},
        "head_pose": {"pitch": 2.1, "yaw": 42.7, "roll": 3.1, "looking_away": True},
        "gaze": {"avg_x": 0.58, "avg_y": 0.12, "off_screen": True},
        "mouth": {"mar": 0.52, "talking": True, "yawning": False},
        "liveness": {"is_live": True, "blinks": 5, "movement": 1.85},
        "objects": {"phones": 1, "persons": 1, "earphones": 0}
    },
    "raw_event_count": 4,
    "confirmed_flags": ["looking_away", "talking", "phone_detected"],
    "suspicion_score": 14.6,
    "verdict": "SUSPICIOUS"
}

SAMPLE_FINAL_REPORT = {
    "session_id": "exam-student-1700000000",
    "session_duration_seconds": 3600.0,
    "total_frames_processed": 10800,
    "cumulative_score": 37.8,
    "verdict": "SUSPICIOUS",
    "total_events": 143,
    "event_log": [
        {"event_type": "looking_away", "points": 2, "timestamp": 1700000042.1, "description": "Detected: looking_away"},
        {"event_type": "phone_detected", "points": 5, "timestamp": 1700000060.3, "description": "Detected: phone_detected"},
        {"event_type": "talking", "points": 3, "timestamp": 1700000060.3, "description": "Detected: talking"},
    ],
    "temporal_summary": {
        "looking_away": {"count": 85, "avg_confidence": 0.82, "is_confirmed": True},
        "talking": {"count": 41, "avg_confidence": 0.85, "is_confirmed": True},
        "phone_detected": {"count": 17, "avg_confidence": 0.90, "is_confirmed": True},
    }
}


if __name__ == "__main__":
    main()
