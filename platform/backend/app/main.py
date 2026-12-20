"""FastAPI entry point for verified, local model inference and aggregate analytics."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .evaluation_summary import read_summary
from .schemas import (
    ImagePredictionRequest,
    MultimodalPredictionRequest,
    TextPredictionRequest,
    TextPredictionResponse,
)


logger = logging.getLogger(__name__)
IMAGE_REASON = (
    "No approved image classifier is active. Evaluated candidates require separate deployment approval."
)
MULTIMODAL_REASON = (
    "No approved fusion classifier is active. Evaluated candidates require separate deployment approval."
)
AI_GENERATION_REASON = (
    "The available Fakeddit labels describe fake/true news categories. "
    "They do not identify AI-generated versus human-created images. "
    "A separately labeled dataset and verified model are required for that capability."
)


class BoundedRequestMiddleware:
    """Bound JSON request bodies even when Content-Length is absent or misleading."""

    def __init__(self, app: Any, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") not in {"POST", "PUT", "PATCH"}
            or not scope.get("path", "").startswith("/api/")
        ):
            await self.app(scope, receive, send)
            return
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body = message.get("body", b"")
            size += len(body)
            if size > self.max_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": "Request body exceeds the 6 MiB limit."},
                )
                await response(scope, receive, send)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break
        delivered = False

        async def bounded_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        await self.app(scope, bounded_receive, send)


def _read_aggregate(path: Path) -> dict[str, Any] | None:
    """Load only the generated JSON summaries, never raw examples or dataset TSVs."""
    try:
        if not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
            return None
        with path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        return result if isinstance(result, dict) else None
    except (OSError, ValueError):
        logger.warning("Could not read the aggregate artifact %s", path.name)
        return None


def _unavailable(modality: str, reason: str) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={"code": "model_unavailable", "modality": modality, "reason": reason},
    )


def _validation_details(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep useful field errors without echoing private or oversized input."""
    return [
        {"type": str(error.get("type", "validation_error"))[:64],
         "loc": [part if isinstance(part, int) else str(part)[:64]
                 for part in error.get("loc", ())[:16]],
         "msg": str(error.get("msg", "Invalid request"))[:512]}
        for error in errors[:16]
    ]


def create_app(predictor: Any = None, artifact_dir: Path | str | None = None, media_predictor: Any = None,
               *, frontend_dir: Path | str | None = None,
               evaluation_summary_path: Path | str | None = None) -> FastAPI:
    settings = Settings()
    artifacts = Path(artifact_dir).resolve() if artifact_dir is not None else settings.artifact_dir
    evaluation_path = Path(evaluation_summary_path).resolve() if evaluation_summary_path is not None else artifacts / "paired_evaluation_summary.json"

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if application.state.predictor is None:
            try:
                # Keep API imports and unavailable-mode tests independent of Torch installation.
                from .inference import Predictor

                application.state.predictor = Predictor(artifacts)
            except Exception:
                logger.exception("Text predictor initialization failed")
                application.state.predictor_error = (
                    "The text model could not be loaded. Check the backend logs and model artifacts."
                )
        if application.state.media_predictor is None:
            try:
                from .media_inference import MediaPredictor

                application.state.media_predictor = MediaPredictor(artifacts)
            except Exception:
                logger.exception("Media predictor initialization failed")
                application.state.media_predictor_error = "Image/fusion artifacts or runtime dependencies could not be loaded."
        yield

    application = FastAPI(
        title="Verity Fake News Detection API",
        description="Local Fakeddit text, image and fusion classification from verified model artifacts.",
        version="0.3.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _validation_details(error.errors())})

    application.state.predictor = predictor
    application.state.predictor_error = None
    application.state.media_predictor = media_predictor
    application.state.media_predictor_error = None
    application.state.artifact_dir = artifacts
    application.add_middleware(BoundedRequestMiddleware, max_bytes=settings.max_request_bytes)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def current_predictor(request: Request) -> Any:
        return request.app.state.predictor

    def model_list(request: Request) -> list[dict[str, Any]]:
        current = current_predictor(request)
        text = [entry | {"modality": "text"} for entry in current.list_models()] if current is not None else []
        media = request.app.state.media_predictor
        return text + (media.list_models() if media is not None else [])

    def media_state(request: Request, modality: str) -> dict[str, Any]:
        current = request.app.state.media_predictor
        available = bool(current is not None and current.available(modality))
        return {"available": available, "reason": None if available else (
            request.app.state.media_predictor_error
            or (current.errors.get(modality) if current is not None else None)
            or (IMAGE_REASON if modality == "image" else MULTIMODAL_REASON))}

    def text_state(request: Request) -> dict[str, Any]:
        current = current_predictor(request)
        available = bool(current is not None and current.available)
        return {
            "available": available,
            "reason": None if available else (
                request.app.state.predictor_error
                or "No trained text model is available. Run the documented training command."
            ),
        }

    @application.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        text = text_state(request)
        return {
            "status": "ok",
            "text_available": text["available"],
            "image_available": media_state(request, "image")["available"],
            "multimodal_available": media_state(request, "multimodal")["available"],
            "reason": text["reason"],
        }

    @application.get("/api/models")
    def models(request: Request) -> dict[str, Any]:
        current = current_predictor(request)
        media = request.app.state.media_predictor
        return {
            "models": model_list(request),
            "selected_model_id": current.selected_model_id if current is not None else None,
            "selected_six_class_model_id": current.registry.get("selected_six_class_model_id") if current is not None and hasattr(current,"registry") else None,
            "capabilities": {
                "text": text_state(request),
                "image": media_state(request, "image"),
                "multimodal": media_state(request, "multimodal"),
            },
        } | {f"selected_{modality}{suffix}_model_id": media.default_id(modality, task) if media is not None and not media.errors.get(modality) else None
             for modality in ("image", "multimodal") for task, suffix in (("binary", ""), ("six_class", "_six_class"))}

    @application.get("/api/analytics")
    def analytics(request: Request) -> dict[str, Any]:
        dataset = _read_aggregate(artifacts / "dataset_audit.json")
        experiments = model_list(request)
        scope = _read_aggregate(artifacts / "training_scope.json")
        if scope is None:
            scope = {
                "description": (
                    "Training provenance is recorded with each experiment."
                    if experiments else "No completed training experiment is available."
                ),
                "experiments": [
                    {"model_id": model.get("id"), "training": model.get("training")}
                    for model in experiments
                ],
            }
        return {
            "dataset": dataset,
            "experiments": experiments,
            "training_scope": scope,
            "available": dataset is not None or bool(experiments),
        }

    @application.get("/api/capabilities")
    def classification_capabilities(request: Request) -> dict[str, Any]:
        return {"classification_scope": "weakly_supervised_fakeddit_categories",
                "independent_fact_verification": False,
                "text": text_state(request), "image": media_state(request, "image"),
                "multimodal": media_state(request, "multimodal"),
                "ai_generated_image_detection": {"available": False, "reason": AI_GENERATION_REASON}}

    @application.get("/api/evaluations/paired")
    def paired_evaluation() -> dict[str, Any]:
        # An unavailable/bad optional aggregate cannot disable working prediction routes.
        return read_summary(evaluation_path)

    @application.post("/api/predict/text", response_model=TextPredictionResponse)
    def predict_text(payload: TextPredictionRequest, request: Request) -> dict[str, Any]:
        current = current_predictor(request)
        if current is None or not current.available:
            raise _unavailable("text", text_state(request)["reason"])
        try:
            return current.predict(payload.text, payload.model_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise _unavailable("text", str(exc)) from exc
        except Exception as exc:
            logger.exception("Text inference failed for model %s", payload.model_id or "default")
            raise _unavailable(
                "text", "The model could not complete inference. Check the backend logs and model artifacts."
            ) from exc

    def predict_media(payload: ImagePredictionRequest, request: Request, modality: str) -> dict[str, Any]:
        current = request.app.state.media_predictor
        state = media_state(request, modality)
        if current is None or (payload.model_id is None and not state["available"]):
            raise _unavailable(modality, state["reason"])
        try:
            if payload.model_id is not None and hasattr(current, "has_models") and not current.has_models(modality):
                raise _unavailable(modality, state["reason"])
            return current.predict(modality, payload.image_base64, text=getattr(payload, "text", None),
                                   model_id=payload.model_id, image_url=payload.image_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("%s inference failed for model %s", modality, payload.model_id or "default")
            raise _unavailable(modality, "The model could not complete inference; check its artifacts and backend logs.") from exc

    @application.post("/api/predict/image", response_model=TextPredictionResponse)
    def predict_image(payload: ImagePredictionRequest, request: Request) -> dict[str, Any]:
        return predict_media(payload, request, "image")

    @application.post("/api/predict/multimodal", response_model=TextPredictionResponse)
    def predict_multimodal(payload: MultimodalPredictionRequest, request: Request) -> dict[str, Any]:
        return predict_media(payload, request, "multimodal")

    # Serve a production frontend when present, without swallowing API errors.
    frontend_dir = Path(frontend_dir).resolve() if frontend_dir is not None else settings.frontend_dir.resolve()
    if (frontend_dir / "index.html").is_file():
        if (frontend_dir / "assets").is_dir():
            application.mount("/assets", StaticFiles(directory=frontend_dir / "assets"), name="assets")

        @application.get("/{path:path}", include_in_schema=False)
        def frontend(path: str) -> FileResponse:
            if path == "api" or path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found.")
            candidate = (frontend_dir / path).resolve()
            if not candidate.is_relative_to(frontend_dir):
                raise HTTPException(status_code=404, detail="File not found.")
            if candidate.is_file():
                return FileResponse(candidate)
            if Path(path).suffix:
                raise HTTPException(status_code=404, detail="File not found.")
            return FileResponse(frontend_dir / "index.html")

    return application


app = create_app()
