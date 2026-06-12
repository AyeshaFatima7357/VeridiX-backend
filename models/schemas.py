from pydantic import BaseModel
from typing import Optional, List


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class DetectionResult(BaseModel):
    status: str                          # "success" | "error"
    verdict: str                         # "AUTHENTIC" | "SUSPICIOUS" | "DEEPFAKE"
    confidence_score: float              # 0.0 – 1.0  (deepfake probability)
    confidence_band: str                 # "0-30" | "31-65" | "66-100"
    explanation: str                     # plain-language summary
    heatmap_base64: Optional[str] = None # base64-encoded JPEG with overlay
    bounding_boxes: Optional[List[BoundingBox]] = None
    model_used: Optional[str] = None     # "sightengine" | "hive"
    cached: bool = False
    message: Optional[str] = None        # error / status messages


class HealthResponse(BaseModel):
    status: str
