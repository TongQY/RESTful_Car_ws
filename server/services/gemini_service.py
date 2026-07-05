from typing import List, Optional

from fastapi import HTTPException, status
from PIL import Image

from server.config import Settings
from server.schemas import Detection
from server.utils import pil_to_jpeg_bytes


class GeminiService:
    """Remote multimodal analysis through Google Gemini."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def model_name(self) -> str:
        return self.settings.gemini_model

    def is_configured(self) -> bool:
        return bool(self.settings.gemini_api_key)

    def _client(self):
        if not self.settings.gemini_api_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "GEMINI_API_KEY is missing. Copy .env.example to .env and set your key."
                ),
            )
        from google import genai

        return genai.Client(api_key=self.settings.gemini_api_key)

    def describe_scene(self, image: Image.Image, research_context: str, question: str) -> str:
        client = self._client()
        image_bytes = pil_to_jpeg_bytes(image)
        prompt = f"""
You are helping a robotics researcher evaluate car-mounted camera frames.
Research context: {research_context}
Task: {question}

Return a concise but useful answer with:
1. scene summary,
2. safety/perception risks,
3. what this frame is useful for in a research dataset.
Do not invent exact measurements that are not visible.
""".strip()

        try:
            from google.genai import types

            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
            )
            return (response.text or "").strip()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Remote Gemini request failed: {exc}",
            ) from exc

    def assess_from_detections(
        self,
        image: Image.Image,
        research_context: str,
        detections: List[Detection],
        heuristic_recommendation: str,
    ) -> str:
        client = self._client()
        image_bytes = pil_to_jpeg_bytes(image)
        compact_detections = [
            {
                "label": det.label,
                "confidence": det.confidence,
                "box_xyxy": det.box_xyxy,
                "area_px": det.area_px,
            }
            for det in detections[:40]
        ]
        prompt = f"""
You are reviewing one frame from a car/robotics perception dataset.
Research context: {research_context}
Local YOLO detections: {compact_detections}
Local heuristic recommendation: {heuristic_recommendation}

Produce a practical research note:
- whether the frame is useful for testing perception,
- the main failure modes to inspect,
- one concrete next action for the researcher.
Keep it under 160 words.
""".strip()

        try:
            from google.genai import types

            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
            )
            return (response.text or "").strip()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Remote Gemini request failed: {exc}",
            ) from exc
