"""vision/face_recognition.py - Identity verification using FaceNet embeddings"""
import cv2
import numpy as np
from typing import Optional
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """
    FaceNet-based identity verification.
    
    Workflow:
      1. Call enroll(frame) once at exam start to store reference embedding.
      2. Call verify(frame) on each subsequent frame.
      3. Returns similarity score (0–1). Score < threshold = identity mismatch.
    """

    def __init__(self, similarity_threshold: float = 0.75, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # MTCNN for alignment, ResNet for embeddings
        self.mtcnn = MTCNN(
            image_size=160,
            margin=20,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            device=self.device,
            keep_all=False,
        )
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

        self.threshold = similarity_threshold
        self.reference_embedding: Optional[torch.Tensor] = None

    def _get_embedding(self, frame: np.ndarray) -> Optional[torch.Tensor]:
        """Extract face embedding from a BGR frame."""
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face_tensor = self.mtcnn(pil_img)
        if face_tensor is None:
            return None
        face_tensor = face_tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.resnet(face_tensor)
        return embedding

    def enroll(self, frame: np.ndarray) -> bool:
        """Store reference embedding from enrollment frame."""
        emb = self._get_embedding(frame)
        if emb is None:
            logger.warning("Enrollment failed: no face detected.")
            return False
        self.reference_embedding = emb
        logger.info("Enrollment successful.")
        return True

    def verify(self, frame: np.ndarray) -> dict:
        """
        Compare current frame face to enrolled reference.
        
        Returns:
            {
                "match": bool,
                "similarity": float,   # cosine similarity 0-1
                "confidence": float
            }
        """
        if self.reference_embedding is None:
            return {"match": False, "similarity": 0.0, "confidence": 0.0, "error": "not_enrolled"}

        emb = self._get_embedding(frame)
        if emb is None:
            return {"match": False, "similarity": 0.0, "confidence": 0.0, "error": "no_face"}

        # Cosine similarity
        sim = torch.nn.functional.cosine_similarity(
            self.reference_embedding, emb
        ).item()
        sim = max(0.0, min(1.0, (sim + 1) / 2))  # normalize -1..1 → 0..1

        return {
            "match": sim >= self.threshold,
            "similarity": round(sim, 4),
            "confidence": round(sim, 4),
        }
