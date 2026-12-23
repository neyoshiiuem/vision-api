"""FastAPI application."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from vision_api import __version__
from vision_api.config import Settings, get_settings
from vision_api.inference import Classifier, Prediction, load_classifier
from vision_api.logging_config import configure_logging
from vision_api.model import count_parameters
from vision_api.preprocessing import InvalidImageError, PreprocessConfig, preprocess
from vision_api.schemas import (
    BatchItem,
    BatchPredictResponse,
    ErrorResponse,
    Health,
    LabelScore,
    ModelInfo,
    PredictResponse,
)

logger = logging.getLogger("vision_api")

ClassifierLoader = Callable[[Settings], Classifier]


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def get_classifier(request: Request) -> Classifier:
    classifier: Classifier | None = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise APIError(503, "model_unavailable", "model is not loaded")
    return classifier


ClassifierDep = Annotated[Classifier, Depends(get_classifier)]
TopK = Annotated[int, Query(ge=1, le=20, description="Number of labels to return")]


def _default_loader(settings: Settings) -> Classifier:
    return load_classifier(settings.model_path, settings.metrics_path, settings.device)


def create_app(
    settings: Settings | None = None, loader: ClassifierLoader = _default_loader
) -> FastAPI:
    """Build the app. `loader` is injectable so tests can supply a tiny random model."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level, settings.log_json)
        if settings.num_threads:
            torch.set_num_threads(settings.num_threads)
        classifier = loader(settings)
        app.state.classifier = classifier
        logger.info(
            "model loaded",
            extra={
                "model": classifier.name,
                "version": classifier.version,
                "device": str(classifier.device),
                "val_accuracy": classifier.val_accuracy,
            },
        )
        yield
        app.state.classifier = None

    app = FastAPI(
        title="vision-api",
        version=__version__,
        description="Fashion-MNIST image classification served with FastAPI + PyTorch.",
        lifespan=lifespan,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
        },
    )
    app.state.settings = settings
    preprocess_config = PreprocessConfig(center_crop=settings.center_crop, invert=settings.invert)

    @app.middleware("http")
    async def request_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
        return response

    @app.exception_handler(APIError)
    async def api_error_handler(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()))
        message = f"{loc}: {first.get('msg', 'invalid request')}" if loc else "invalid request"
        return JSONResponse(
            status_code=422, content={"error": {"code": "validation_error", "message": message}}
        )

    async def read_and_preprocess(upload: UploadFile) -> np.ndarray:
        name = upload.filename or "<unnamed>"
        content_type = (upload.content_type or "").split(";")[0].strip().lower()
        if content_type not in settings.allowed_content_types:
            allowed = ", ".join(sorted(settings.allowed_content_types))
            raise APIError(
                415,
                "unsupported_media_type",
                f"{name}: content type '{content_type or 'missing'}' not allowed (use {allowed})",
            )
        # Read one byte past the limit so oversize uploads are rejected without
        # buffering arbitrarily large bodies into memory twice.
        data = await upload.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise APIError(
                413,
                "payload_too_large",
                f"{name}: exceeds the {settings.max_upload_bytes} byte limit",
            )
        try:
            return preprocess(data, preprocess_config, max_side=settings.max_image_side)
        except InvalidImageError as exc:
            raise APIError(400, "invalid_image", f"{name}: {exc}") from exc

    def to_scores(preds: list[Prediction]) -> list[LabelScore]:
        return [
            LabelScore(label=p.label, class_id=p.class_id, probability=round(p.probability, 6))
            for p in preds
        ]

    @app.post("/v1/predict", response_model=PredictResponse, tags=["inference"])
    async def predict(
        classifier: ClassifierDep,
        file: Annotated[UploadFile, File(description="Image file (PNG, JPEG, WebP, BMP)")],
        top_k: TopK = settings.default_top_k,
    ) -> PredictResponse:
        x = await read_and_preprocess(file)
        results, elapsed_ms = classifier.predict(x[np.newaxis], top_k)
        return PredictResponse(
            filename=file.filename,
            predictions=to_scores(results[0]),
            inference_ms=round(elapsed_ms, 3),
        )

    @app.post("/v1/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
    async def predict_batch(
        classifier: ClassifierDep,
        files: Annotated[list[UploadFile], File(description="One or more image files")],
        top_k: TopK = settings.default_top_k,
    ) -> BatchPredictResponse:
        if len(files) > settings.max_batch_size:
            raise APIError(
                413,
                "batch_too_large",
                f"{len(files)} files sent; the limit is {settings.max_batch_size}",
            )
        arrays = [await read_and_preprocess(f) for f in files]
        results, elapsed_ms = classifier.predict(np.stack(arrays), top_k)
        return BatchPredictResponse(
            count=len(files),
            results=[
                BatchItem(filename=f.filename, predictions=to_scores(r))
                for f, r in zip(files, results, strict=True)
            ],
            inference_ms=round(elapsed_ms, 3),
        )

    @app.get("/v1/model", response_model=ModelInfo, tags=["model"])
    async def model_info(classifier: ClassifierDep) -> ModelInfo:
        dataset = classifier.metrics.get("dataset")
        return ModelInfo(
            name=classifier.name,
            version=classifier.version,
            classes=list(classifier.classes),
            input_size=[1, preprocess_config.size, preprocess_config.size],
            parameters=count_parameters(classifier.model),
            val_accuracy=classifier.val_accuracy,
            test_accuracy=classifier.test_accuracy,
            dataset=str(dataset) if dataset is not None else None,
        )

    @app.get("/healthz", response_model=Health, tags=["ops"])
    async def healthz(request: Request) -> Health:
        loaded = getattr(request.app.state, "classifier", None) is not None
        return Health(status="ok" if loaded else "degraded", model_loaded=loaded)

    return app


app = create_app()
