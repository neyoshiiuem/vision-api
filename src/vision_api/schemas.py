"""Pydantic v2 response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LabelScore(BaseModel):
    label: str
    class_id: int = Field(ge=0)
    probability: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    filename: str | None
    predictions: list[LabelScore]
    inference_ms: float = Field(description="Model forward pass time for this request")


class BatchItem(BaseModel):
    filename: str | None
    predictions: list[LabelScore]


class BatchPredictResponse(BaseModel):
    count: int
    results: list[BatchItem]
    inference_ms: float = Field(description="Single forward pass time for the whole batch")


class ModelInfo(BaseModel):
    name: str
    version: str
    classes: list[str]
    input_size: list[int] = Field(description="[channels, height, width]")
    parameters: int
    val_accuracy: float | None
    test_accuracy: float | None
    dataset: str | None


class Health(BaseModel):
    status: str
    model_loaded: bool


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
