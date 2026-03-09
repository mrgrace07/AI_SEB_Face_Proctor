"""app/routes/proctoring.py - FastAPI route handlers"""
import base64
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from app.models.schemas import (
    StartSessionRequest, StartSessionResponse,
    ProcessFrameRequest, ProcessFrameResponse,
    EndSessionRequest, SessionReport,
)
from app.services.proctoring_service import create_session, get_session, remove_session

router = APIRouter(prefix="/api/v1", tags=["proctoring"])


def decode_frame(b64_str: str) -> np.ndarray:
    """Decode base64 image string to BGR numpy array."""
    img_bytes = base64.b64decode(b64_str)
    arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image data")
    return frame


@router.post("/start-session", response_model=StartSessionResponse)
async def start_session(req: StartSessionRequest):
    """
    Initialize a proctoring session and enroll the student's face.
    Must be called before processing frames.
    """
    if get_session(req.session_id):
        raise HTTPException(status_code=409, detail=f"Session {req.session_id} already exists")

    frame = decode_frame(req.reference_image_b64)
    session = create_session(req.session_id, req.config)
    result = session.start(frame)

    return StartSessionResponse(**result)


@router.post("/process-frame", response_model=ProcessFrameResponse)
async def process_frame(req: ProcessFrameRequest):
    """
    Process a single video frame through the full proctoring pipeline.
    Returns detections, flags, and current suspicion score.
    """
    session = get_session(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session {req.session_id} not found")

    frame = decode_frame(req.frame_b64)
    result = session.process_frame(frame)

    return ProcessFrameResponse(**result)


@router.post("/end-session", response_model=SessionReport)
async def end_session(req: EndSessionRequest):
    """
    End the proctoring session and return the final comprehensive report.
    """
    session = get_session(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session {req.session_id} not found")

    report = session.end()
    remove_session(req.session_id)

    return SessionReport(**report)


@router.get("/report/{session_id}")
async def get_report(session_id: str):
    """
    Get current state of an active session without ending it.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")

    return session.scorer.summary()
