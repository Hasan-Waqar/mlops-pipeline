"""
serving/app.py
--------------
FastAPI inference API for the trained ML model.

Endpoints:
  POST /predict  – Accept JSON feature input, return prediction + confidence.
  GET  /metrics  – Return Prometheus-format metrics.
  GET  /health   – Return {"status": "ok"} for load-balancer health checks.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, JSONResponse
from pydantic import BaseModel, field_validator
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

# ---------------------------------------------------------------------------
# Path bootstrapping
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from exporter.metrics import (  # noqa: E402
    model_accuracy,
    response_delay_seconds,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("serving")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "model")))
MODEL_VERSION_FILE = MODEL_DIR / "model_version.json"

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_latest_model():
    """
    Load the serialized model with the highest version number.
    Falls back to the most recently modified .pkl if version file is missing.
    """
    # Prefer explicit version file
    if MODEL_VERSION_FILE.exists():
        meta = json.loads(MODEL_VERSION_FILE.read_text())
        version = meta.get("version", 1)
        accuracy = meta.get("accuracy", 0.0)
        model_path = MODEL_DIR / f"model_v{version}.pkl"
        if model_path.exists():
            clf = joblib.load(model_path)
            logger.info("Loaded model v%d (accuracy=%.4f).", version, accuracy)
            model_accuracy.set(accuracy)
            return clf, version

    # Fallback: find the latest pkl file
    pkls = sorted(MODEL_DIR.glob("model_v*.pkl"))
    if not pkls:
        logger.warning("No model .pkl found in %s – /predict will fail.", MODEL_DIR)
        return None, 0

    model_path = pkls[-1]
    clf = joblib.load(model_path)
    version = int(model_path.stem.split("_v")[-1])
    logger.info("Fallback: loaded %s.", model_path.name)
    return clf, version


# Load model at startup
_clf, _model_version = load_latest_model()

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MLOps Inference API",
    description="Serves predictions for the MLOps course project.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    features: list[float]

    @field_validator("features")
    @classmethod
    def non_empty(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("features must not be empty")
        return v


class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    model_version: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_class=JSONResponse)
def health() -> dict[str, str]:
    """Health check — returns 200 with {"status": "ok"}."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> dict[str, Any]:
    """
    Accept a JSON body with a `features` array and return the predicted class
    and the model's confidence (probability of the predicted class).
    """
    global _clf, _model_version

    if _clf is None:
        # Attempt a hot-reload in case the model was trained after startup.
        _clf, _model_version = load_latest_model()
        if _clf is None:
            raise HTTPException(
                status_code=503,
                detail="Model not available. Run training first."
            )

    start = time.perf_counter()
    try:
        X = np.array([request.features], dtype=float)
        pred = int(_clf.predict(X)[0])
        proba = _clf.predict_proba(X)[0]
        confidence = float(proba[pred])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        elapsed = time.perf_counter() - start
        response_delay_seconds.observe(elapsed)

    return {
        "prediction": pred,
        "confidence": round(confidence, 4),
        "model_version": _model_version,
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> PlainTextResponse:
    """Return Prometheus-format metrics for scraping."""
    data = generate_latest()
    return PlainTextResponse(content=data.decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Entry-point (for local development)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("serving.app:app", host="0.0.0.0", port=8000, reload=False)
