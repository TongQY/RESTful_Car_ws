from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="RESTful_Car_ws", alias="APP_NAME")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    yolo_model: str = Field(default="yolo11n.pt", alias="YOLO_MODEL")
    yolo_confidence: float = Field(default=0.25, alias="YOLO_CONFIDENCE", ge=0.0, le=1.0)

    max_image_mb: int = Field(default=8, alias="MAX_IMAGE_MB", ge=1, le=100)


@lru_cache
def get_settings() -> Settings:
    return Settings()
