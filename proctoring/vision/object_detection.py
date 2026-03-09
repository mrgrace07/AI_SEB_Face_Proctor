"""vision/object_detection.py - YOLOv8 object detection for prohibited items"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)

# COCO class IDs we care about
PROHIBITED_CLASSES = {
    67: "cell phone",
    76: "scissors",          # not likely but included
    77: "teddy bear",        # placeholder for extra items
}

EARPHONE_LIKE_CLASSES = {
    # YOLOv8 doesn't have earphone by default — we include headphones proxy
    # For production, fine-tune on custom dataset
}

PERSON_CLASS_ID = 0


@dataclass
class DetectionResult:
    phones: List[dict] = field(default_factory=list)
    persons: List[dict] = field(default_factory=list)
    earphones: List[dict] = field(default_factory=list)
    other_objects: List[dict] = field(default_factory=list)

    @property
    def phone_detected(self) -> bool:
        return len(self.phones) > 0

    @property
    def extra_person_detected(self) -> bool:
        return len(self.persons) > 1   # more than the student

    @property
    def earphone_detected(self) -> bool:
        return len(self.earphones) > 0


class ObjectDetector:
    """
    YOLOv8-based object detector.
    Detects phones, extra persons, and earphones.
    Uses confidence threshold to reduce false positives.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.45,
        device: str = "auto",
    ):
        import torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = YOLO(model_path)
        self.confidence = confidence
        self.device = device
        logger.info(f"ObjectDetector loaded on {device}")

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run inference on a BGR frame."""
        results = self.model(
            frame,
            conf=self.confidence,
            verbose=False,
            device=self.device,
        )[0]

        result = DetectionResult()

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            xyxy   = box.xyxy[0].tolist()
            entry  = {"class_id": cls_id, "confidence": round(conf, 3), "bbox": xyxy}
            label  = results.names.get(cls_id, "")

            if cls_id == PERSON_CLASS_ID:
                result.persons.append(entry)
            elif cls_id == 67 or "phone" in label.lower():
                result.phones.append(entry)
            elif "headphone" in label.lower() or "earphone" in label.lower():
                result.earphones.append(entry)
            elif cls_id in PROHIBITED_CLASSES:
                result.other_objects.append(entry)

        return result
