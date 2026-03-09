# 🎯 AI Face Monitoring & Proctoring System

A production-ready, modular pipeline for real-time online exam proctoring. The system uses temporal pattern analysis (not single-frame rules) to distinguish natural human behavior from suspicious activity — minimizing false positives while catching genuine cheating.

---

## 📁 Project Structure

```
proctoring/
├── app/
│   ├── main.py                    # FastAPI entrypoint
│   ├── routes/proctoring.py       # API route handlers
│   ├── models/schemas.py          # Pydantic request/response models
│   └── services/proctoring_service.py  # Orchestration pipeline
├── vision/
│   ├── face_detection.py          # MediaPipe face detector + IoU tracker
│   ├── face_recognition.py        # FaceNet identity verification
│   ├── head_pose.py               # solvePnP pitch/yaw/roll estimation
│   ├── gaze_tracking.py           # MediaPipe iris gaze direction
│   ├── mouth_detection.py         # MAR-based talking/yawning detection
│   ├── object_detection.py        # YOLOv8 phone/earphone/person detection
│   └── liveness.py                # Anti-spoofing blink + micro-movement
├── core/
│   ├── temporal_analyzer.py       # Sliding window event smoother
│   └── scoring_engine.py          # Weighted + time-decayed scoring
├── config/
│   ├── settings.yaml              # All thresholds & weights (configurable)
│   └── config.py                  # Config loader
├── tests/
│   └── test_modules.py            # Unit tests (pytest)
├── examples/
│   └── api_client_example.py      # End-to-end API usage example
├── webcam_demo.py                 # Standalone live demo (no API needed)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## ⚙️ Environment Setup

### 1. Create Virtual Environment
```bash
python3.10 -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. GPU Setup (Optional)
If you have a CUDA GPU:
```bash
# Check your CUDA version
nvidia-smi

# Install matching PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

The system auto-detects GPU availability. No code changes needed.

### 4. Download YOLO Weights
On first run, YOLOv8 nano weights download automatically (~6MB):
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

---

## 🚀 Running the System

### Option A: Live Webcam Demo (No API)
```bash
python webcam_demo.py
# Press SPACE to enroll, Q to quit
```

### Option B: FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Swagger UI: http://localhost:8000/docs
```

### Option C: Docker
```bash
# CPU
docker compose --profile cpu up

# GPU
docker compose --profile gpu up
```

---

## 🌐 API Reference

### POST `/api/v1/start-session`
Enroll the student's face and initialize the session.
```json
{
  "session_id": "exam-001",
  "reference_image_b64": "<base64-encoded-jpeg>",
  "config": { "yaw_limit": 30 }
}
```

### POST `/api/v1/process-frame`
Process one video frame. Call at 1–5 FPS.
```json
{
  "session_id": "exam-001",
  "frame_b64": "<base64-encoded-jpeg>"
}
```
**Response:**
```json
{
  "frame_id": 15,
  "confirmed_flags": ["looking_away", "phone_detected"],
  "suspicion_score": 14.6,
  "verdict": "SUSPICIOUS",
  "detections": { ... }
}
```

### POST `/api/v1/end-session`
End session and get full timeline report.

### GET `/api/v1/report/{session_id}`
Get current score without ending the session.

---

## 🧩 Vision Pipeline

| Module | Method | Key Output |
|--------|--------|------------|
| Face Detection | MediaPipe FaceMesh + IoU tracking | Face count, landmarks, track IDs |
| Identity Verification | FaceNet (VGGFace2) cosine similarity | match: bool, similarity: float |
| Head Pose | solvePnP with 6 canonical landmarks | pitch, yaw, roll (degrees) |
| Gaze Tracking | MediaPipe iris landmark centroids | avg_gaze_x/y (–1 to +1) |
| Mouth Detection | MAR + temporal variance | is_talking, is_yawning |
| Object Detection | YOLOv8n | phone/earphone/extra person counts |
| Liveness | EAR blink + nose micro-movement | is_live, blink_count |

---

## ⏱️ Temporal Analysis

The `TemporalAnalyzer` maintains a **sliding 10-second window**.  
An event must appear in **≥3 frames** within that window to be confirmed.

This means:
- One frame glancing away → **ignored**
- Sustained 3+ second looking away → **flagged**
- Single frame phone in view → **ignored**
- Phone consistently visible → **flagged**

---

## ⚖️ Scoring System

| Event | Points | Trigger |
|-------|--------|---------|
| Looking away | +2 | Head pose yaw > 30° AND gaze off-screen |
| Talking | +3 | MAR > 0.45 with motion variance |
| Phone detected | +5 | YOLOv8 phone class confidence > 0.45 |
| Earphone | +3 | YOLOv8 earphone detection |
| Multiple faces | +10 | >1 face in frame |
| No face | +4 | No face detected |
| Identity mismatch | +10 | Cosine similarity < 0.75 |
| Liveness fail | +8 | No blink in 8s or no movement |

**Verdict thresholds:**
- `NORMAL` — score < 10
- `SUSPICIOUS` — score 10–50
- `CHEATING` — score > 50

Score **decays over time** (half-life = 2 minutes) — old incidents fade.

---

## 🧪 Running Tests
```bash
pytest tests/ -v
```

---

## ⚠️ Design Principles

1. **Temporal patterns, not single frames** — every flag requires sustained evidence
2. **Time decay** — old events don't haunt the student forever
3. **Configurable thresholds** — adjust `config/settings.yaml` per exam type
4. **Graceful degradation** — missing face, failed landmarks → handled without crash
5. **Modular** — each vision module is independently testable and replaceable

---

## 🔧 Configuration Reference (`config/settings.yaml`)

```yaml
thresholds:
  yaw_limit: 30           # degrees before head-turn is flagged
  face_similarity_threshold: 0.75  # lower = stricter identity check
  liveness_blink_interval: 8       # seconds before no-blink = liveness fail

temporal:
  window_seconds: 10      # sliding window size
  min_frames_for_flag: 3  # confirmations needed

scoring:
  weights:
    phone_detected: 5     # increase for high-stakes exams
```
