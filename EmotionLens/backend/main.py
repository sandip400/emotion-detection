"""
EmotionLens — FastAPI Backend
Receives image frames from Flutter, analyses with DeepFace,
returns dominant emotion, confidence scores & bounding box.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from typing import Any

import cv2
import numpy as np
from deepface import DeepFace
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("emotionlens")

# ─────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────
app = FastAPI(
    title="EmotionLens API",
    description="Real-time facial emotion analysis powered by DeepFace",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Pre-warm DeepFace emotion model so first client frames are instant."""
    try:
        log.info("Pre-warming DeepFace emotion model...")
        dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
        DeepFace.analyze(dummy_img, actions=["emotion"], enforce_detection=False, silent=True)
        log.info("DeepFace model pre-warmed successfully!")
    except Exception as e:
        log.error(f"Failed to pre-warm DeepFace model: {e}")

# ─────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────
class BoundingBox(BaseModel):
    x: int
    y: int
    w: int
    h: int


class EmotionResult(BaseModel):
    dominant_emotion: str
    confidence: float                       # 0-100
    scores: dict[str, float]               # all emotions
    bounding_box: BoundingBox | None
    processing_ms: float


class Base64Request(BaseModel):
    image: str                              # raw base64, no data-URI prefix


class HealthResponse(BaseModel):
    status: str
    deepface_ready: bool


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
EMOTION_ORDER = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def _bytes_to_cv2(raw: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR array."""
    buf = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image — unsupported format or corrupt data.")
    return img


def _analyse(img: np.ndarray) -> EmotionResult:
    """Run DeepFace and pack the result into EmotionResult."""
    t0 = time.perf_counter()

    try:
        results = DeepFace.analyze(
            img,
            actions=["emotion"],
            enforce_detection=True,
            silent=True,
            detector_backend="opencv",   # fastest; swap to 'retinaface' for accuracy
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - t0) * 1000

    face = results[0] if isinstance(results, list) else results

    dominant    = face["dominant_emotion"]
    raw_scores  = face["emotion"]           # already 0-100 from DeepFace
    confidence  = float(raw_scores.get(dominant, 0.0))

    # Normalise to ensure all seven labels are present
    scores = {e: float(raw_scores.get(e, 0.0)) for e in EMOTION_ORDER}

    region = face.get("region", {})
    bbox   = None
    if region and region.get("w", 0) > 0:
        bbox = BoundingBox(
            x=int(region.get("x", 0)),
            y=int(region.get("y", 0)),
            w=int(region.get("w", 0)),
            h=int(region.get("h", 0)),
        )

    return EmotionResult(
        dominant_emotion=dominant,
        confidence=confidence,
        scores=scores,
        bounding_box=bbox,
        processing_ms=round(elapsed_ms, 2),
    )


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> Any:
    """Quick liveness check — also verifies DeepFace is importable."""
    return {"status": "ok", "deepface_ready": True}


@app.post("/analyse/upload", response_model=EmotionResult, tags=["emotion"])
async def analyse_upload(file: UploadFile = File(...)) -> Any:
    """
    Accept a JPEG/PNG frame via multipart/form-data.
    Flutter camera plugin typically saves to JPEG, so this is the primary endpoint.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file received.")

    log.info("analyse_upload  size=%d bytes  content_type=%s", len(raw), file.content_type)

    try:
        img = _bytes_to_cv2(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return _analyse(img)


@app.post("/analyse/base64", response_model=EmotionResult, tags=["emotion"])
async def analyse_base64(body: Base64Request) -> Any:
    """
    Accept a raw base64-encoded image string (no data-URI prefix).
    Use this if you prefer JSON over multipart from Flutter.
    """
    try:
        raw = base64.b64decode(body.image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 payload.") from exc

    log.info("analyse_base64  decoded_size=%d bytes", len(raw))

    try:
        img = _bytes_to_cv2(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return _analyse(img)


# ─────────────────────────────────────────────
# STATIC FILES SERVING (Single-Service Deployment)
# ─────────────────────────────────────────────
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    log.info(f"Serving frontend static files from: {static_dir}")
else:
    log.warning(f"Static directory not found at: {static_dir}. Frontend will not be served.")


# ─────────────────────────────────────────────
# ENTRY POINT (dev)
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)