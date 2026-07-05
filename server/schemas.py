from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ImageRequest(BaseModel):
    image_base64: str = Field(
        ...,
        description="Base64 image string. A data URL prefix is allowed.",
        min_length=16,
    )
    confidence: Optional[float] = Field(
        default=None,
        description="Optional YOLO confidence threshold override.",
        ge=0.0,
        le=1.0,
    )


class Detection(BaseModel):
    label: str
    confidence: float
    box_xyxy: List[float] = Field(description="Bounding box as [x1, y1, x2, y2].")
    area_px: float


class DetectResponse(BaseModel):
    model: str
    image_width: int
    image_height: int
    inference_ms: float
    detections: List[Detection]


class DescribeSceneRequest(BaseModel):
    image_base64: str = Field(..., min_length=16)
    research_context: str = Field(
        default="autonomous driving and mobile robotics perception",
        description="Your research context. Used to steer the remote AI analysis.",
        max_length=1000,
    )
    question: str = Field(
        default="Describe the scene and identify risks relevant to autonomous driving research.",
        max_length=1000,
    )


class DescribeSceneResponse(BaseModel):
    model: str
    summary: str
    recommended_use: str
    raw_remote_response: Optional[str] = None


class AssessSceneRequest(BaseModel):
    image_base64: str = Field(..., min_length=16)
    research_context: str = Field(
        default="autonomous driving perception validation",
        max_length=1000,
    )
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class RiskItem(BaseModel):
    name: str
    severity: Literal["low", "medium", "high"]
    reason: str


class AssessSceneResponse(BaseModel):
    local_model: str
    remote_model: str
    image_width: int
    image_height: int
    inference_ms: float
    detections: List[Detection]
    risks: List[RiskItem]
    recommendation: str
    remote_summary: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app: str
    local_component: Dict[str, Any]
    remote_component: Dict[str, Any]


class ErrorResponse(BaseModel):
    detail: str
