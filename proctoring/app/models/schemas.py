"""app/models/schemas.py - Pydantic request/response schemas"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import time


class StartSessionRequest(BaseModel):
    session_id: str = Field(..., description="Unique exam session identifier")
    reference_image_b64: str = Field(..., description="Base64-encoded reference frame (enrollment photo)")
    config: Optional[Dict[str, Any]] = Field(default=None, description="Optional config overrides")


class StartSessionResponse(BaseModel):
    session_id: str
    enrolled: bool
    message: str


class ProcessFrameRequest(BaseModel):
    session_id: str
    frame_b64: str = Field(..., description="Base64-encoded JPEG/PNG frame")
    timestamp: Optional[float] = Field(default_factory=time.time)


class ProcessFrameResponse(BaseModel):
    session_id: str
    frame_id: int
    timestamp: float
    detections: Dict[str, Any]
    confirmed_flags: List[str]
    suspicion_score: float
    verdict: str


class EndSessionRequest(BaseModel):
    session_id: str


class SessionReport(BaseModel):
    session_id: str
    session_duration_seconds: float
    total_frames_processed: int
    cumulative_score: float
    verdict: str
    total_events: int
    event_log: List[Dict[str, Any]]
    temporal_summary: Dict[str, Any]
