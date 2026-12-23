"""Runtime configuration, read from environment variables prefixed with VISION_."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from vision_api.preprocessing import InvertMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VISION_", env_file=".env", extra="ignore")

    model_path: Path = Path("artifacts/model.pt")
    metrics_path: Path = Path("artifacts/metrics.json")
    device: str = "cpu"
    num_threads: int | None = Field(default=None, ge=1)

    max_upload_bytes: int = Field(default=2 * 1024 * 1024, ge=1)
    max_batch_size: int = Field(default=16, ge=1)
    max_image_side: int = Field(default=4096, ge=28)
    allowed_content_types: frozenset[str] = frozenset(
        {"image/png", "image/jpeg", "image/webp", "image/bmp"}
    )
    default_top_k: int = Field(default=3, ge=1)

    center_crop: bool = True
    invert: InvertMode = "auto"

    log_level: str = "INFO"
    log_json: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
