import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from server.config import get_settings
from server.schemas import (
    AssessSceneRequest,
    AssessSceneResponse,
    DescribeSceneRequest,
    DescribeSceneResponse,
    DetectResponse,
    ErrorResponse,
    HealthResponse,
    ImageRequest,
)
from server.services.gemini_service import GeminiService
from server.services.risk_service import build_recommendation, build_risks
from server.services.yolo_service import YOLOService
from server.utils import decode_base64_image

settings = get_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(settings.app_name)

yolo_service = YOLOService(settings)
gemini_service = GeminiService(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s", settings.app_name)
    yield
    logger.info("Stopping %s", settings.app_name)


app = FastAPI(
    title="RESTful_Car_ws",
    version="1.0.0",
    description=(
        "A FastAPI REST service for car/robotics perception research. "
        "It combines local YOLO detections with remote Gemini scene reasoning."
    ),
    lifespan=lifespan,
    responses={400: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "app": settings.app_name,
        "message": "Open /docs for the API documentation.",
        "endpoints": ["/health", "/detect", "/scene/describe", "/scene/assess"],
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        local_component={
            "type": "Ultralytics YOLO",
            "model": settings.yolo_model,
            "lazy_loaded": True,
        },
        remote_component={
            "type": "Google Gemini",
            "model": settings.gemini_model,
            "configured": gemini_service.is_configured(),
        },
    )


@app.post("/detect", response_model=DetectResponse, tags=["local-yolo"])
def detect_objects(payload: ImageRequest) -> DetectResponse:
    """Run the local YOLO component on one base64 image."""

    image, _ = decode_base64_image(payload.image_base64, settings.max_image_mb)
    return yolo_service.detect(image, confidence=payload.confidence)


@app.post("/scene/describe", response_model=DescribeSceneResponse, tags=["remote-gemini"])
def describe_scene(payload: DescribeSceneRequest) -> DescribeSceneResponse:
    """Use remote Gemini vision to describe a car/robotics scene."""

    image, _ = decode_base64_image(payload.image_base64, settings.max_image_mb)
    summary = gemini_service.describe_scene(
        image=image,
        research_context=payload.research_context,
        question=payload.question,
    )
    return DescribeSceneResponse(
        model=settings.gemini_model,
        summary=summary,
        recommended_use=(
            "Use this endpoint when you need a human-readable scene note for dataset triage, "
            "experiment logs, or quick qualitative inspection."
        ),
        raw_remote_response=summary,
    )


@app.post("/scene/assess", response_model=AssessSceneResponse, tags=["cloud-plus-local"])
def assess_scene(payload: AssessSceneRequest) -> AssessSceneResponse:
    """Combine local YOLO detections with remote Gemini reasoning.

    This endpoint is the main project endpoint: local perception first, then remote
    interpretation that turns the detection output into a research-useful note.
    """

    image, _ = decode_base64_image(payload.image_base64, settings.max_image_mb)
    detection_result = yolo_service.detect(image, confidence=payload.confidence)
    risks = build_risks(
        detection_result.detections,
        detection_result.image_width,
        detection_result.image_height,
    )
    recommendation = build_recommendation(risks, detection_result.detections)
    remote_summary = gemini_service.assess_from_detections(
        image=image,
        research_context=payload.research_context,
        detections=detection_result.detections,
        heuristic_recommendation=recommendation,
    )

    return AssessSceneResponse(
        local_model=settings.yolo_model,
        remote_model=settings.gemini_model,
        image_width=detection_result.image_width,
        image_height=detection_result.image_height,
        inference_ms=detection_result.inference_ms,
        detections=detection_result.detections,
        risks=risks,
        recommendation=recommendation,
        remote_summary=remote_summary,
    )
