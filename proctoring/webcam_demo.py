"""webcam_demo.py - Run the proctoring pipeline live on webcam (no API)"""
import cv2
import sys
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.services.proctoring_service import ProctoringSession


def draw_overlay(frame: np.ndarray, result: dict):
    """Draw detection info on the frame."""
    h, w = frame.shape[:2]
    verdict = result.get("verdict", "UNKNOWN")
    score   = result.get("suspicion_score", 0.0)
    flags   = result.get("confirmed_flags", [])

    color = {"NORMAL": (0, 200, 0), "SUSPICIOUS": (0, 165, 255), "CHEATING": (0, 0, 220)}.get(verdict, (200, 200, 200))

    cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.putText(frame, f"Verdict: {verdict}  Score: {score:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Flags: {', '.join(flags) or 'none'}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    det = result.get("detections", {})
    pose = det.get("head_pose", {})
    if pose:
        cv2.putText(frame, f"Y:{pose.get('yaw',0):.0f} P:{pose.get('pitch',0):.0f}",
                    (w - 160, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    session = ProctoringSession("webcam_demo")

    # ── Enrollment phase ────────────────────────────────────────────────────
    print("Press [SPACE] to enroll your face, [Q] to quit")
    enrolled = False
    while not enrolled:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, "Press SPACE to enroll", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Proctoring Demo", frame)
        key = cv2.waitKey(100) & 0xFF
        if key == ord(" "):
            result = session.start(frame)
            print(result["message"])
            enrolled = result["enrolled"]
        elif key == ord("q"):
            break

    # ── Processing phase ─────────────────────────────────────────────────────
    FPS_TARGET = 3
    frame_interval = 1.0 / FPS_TARGET
    last_process = 0.0

    print("Monitoring started. Press [Q] to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()
        if now - last_process >= frame_interval:
            result = session.process_frame(frame)
            last_process = now
            print("Flags:", result['confirmed_flags'], 
          "Score:", result['suspicion_score'])

            frame = draw_overlay(frame, result)

        cv2.imshow("Proctoring Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── Final report ─────────────────────────────────────────────────────────
    report = session.end()
    print("\n" + "="*50)
    print("FINAL REPORT")
    print("="*50)
    print(f"Verdict:  {report['verdict']}")
    print(f"Score:    {report['cumulative_score']}")
    print(f"Duration: {report['session_duration_seconds']:.0f}s")
    print(f"Events:   {report['total_events']}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
