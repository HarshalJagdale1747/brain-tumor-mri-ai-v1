"""Lightweight FastAPI Inference & Dashboard Server optimized for Render Free Tier.

- NEVER triggers model training on startup.
- Serves the 9-page Medical AI frontend and REST API endpoints.
- Dynamically resolves "Best Model" from actual evaluation_summary.json metrics.
"""
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from shared.config import (
    ARTIFACTS_DIR,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    MAX_UPLOAD_MB,
    MODEL_REGISTRY,
    MODEL_STORAGE_PROVIDER,
    MODEL_VERSION,
    PROJECT_ROOT,
)
from shared.preprocessing import preprocess_for_inference
from backend.model_loader import ModelManager

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUMMARY_PATH = ARTIFACTS_DIR / "evaluation_summary.json"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="AI Based Brain Tumor Detection and Classification API",
    version="1.0.0",
    description="Lightweight inference and comparative evaluation API for Brain MRI classification.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model_manager = ModelManager(max_cached=1)


def load_evaluation_summary() -> Dict[str, Any]:
    if not SUMMARY_PATH.exists():
        raise HTTPException(status_code=500, detail="evaluation_summary.json not found.")
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def compute_best_model_key(summary: Dict[str, Any]) -> str:
    """Dynamically determine best model from actual evaluated metrics (never hardcoded)."""
    models = summary.get("models", {})
    evaluated = [
        (k, m)
        for k, m in models.items()
        if m.get("status") == "evaluated" and m.get("metrics") and m["metrics"].get("macro")
    ]
    if not evaluated:
        raise HTTPException(status_code=503, detail="No evaluated models available to determine Best Model.")
    evaluated.sort(
        key=lambda item: (
            item[1]["metrics"]["macro"].get("f1", 0.0),
            item[1]["metrics"]["macro"].get("accuracy", 0.0),
        ),
        reverse=True,
    )
    return evaluated[0][0]


@app.get("/api/health")
def health() -> Dict[str, Any]:
    summary = load_evaluation_summary()
    best_key = compute_best_model_key(summary)
    return {
        "status": "ok",
        "mode": "inference_only",
        "storage_provider": MODEL_STORAGE_PROVIDER,
        "model_version": MODEL_VERSION,
        "best_model_key": best_key,
        "best_model_name": MODEL_REGISTRY[best_key]["display_name"],
        "available_weights": {k: model_manager.is_available(k) for k in MODEL_REGISTRY},
    }


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    summary = load_evaluation_summary()
    best_key = compute_best_model_key(summary)
    items = []
    for k, meta in MODEL_REGISTRY.items():
        m_info = summary.get("models", {}).get(k, {})
        items.append({
            "key": k,
            "display_name": meta["display_name"],
            "status": m_info.get("status", "pending_training"),
            "weights_ready": model_manager.is_available(k),
            "is_best": k == best_key,
        })
    return {"best_model_key": best_key, "models": items}


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    summary = load_evaluation_summary()
    best_key = compute_best_model_key(summary)
    best = summary["models"][best_key]
    m = best["metrics"]["macro"]
    summary["best_model"] = {
        "key": best_key,
        "display_name": best["display_name"],
        "selection_criterion": "Highest Macro F1-Score (tie-breaker: Test Accuracy)",
        "reason": (
            f"{best['display_name']} is the best performing model based on the evaluated test metrics, "
            f"achieving {m['accuracy']*100:.2f}% test accuracy, {m['f1']*100:.2f}% Macro F1-score, "
            f"{m['f2']*100:.2f}% Macro F2-score, and {m['precision']*100:.2f}% Macro Precision."
        ),
    }
    return summary


@app.get("/api/training-history")
def get_training_history() -> Dict[str, Any]:
    summary = load_evaluation_summary()
    return {
        "dataset": summary.get("dataset"),
        "histories": {
            k: {
                "display_name": v.get("display_name"),
                "status": v.get("status"),
                "hyperparameters": v.get("hyperparameters"),
                "history": v.get("history"),
            }
            for k, v in summary.get("models", {}).items()
        },
    }


@app.post("/api/predict")
async def predict_mri(
    file: UploadFile = File(...),
    model_key: str = Form("best"),
) -> Dict[str, Any]:
    filename = file.filename or "uploaded_mri.png"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported format. Upload JPG, JPEG, or PNG.")

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit.")

    summary = load_evaluation_summary()
    resolved_key = compute_best_model_key(summary) if model_key == "best" else model_key
    if resolved_key not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown model_key: {model_key}")

    try:
        batch, dims = preprocess_for_inference(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        model = model_manager.get_model(resolved_key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    t0 = time.perf_counter()
    probs = model.predict(batch, verbose=0)[0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    probs = np.asarray(probs, dtype=np.float64)
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]

    return {
        "filename": filename,
        "dimensions": dims,
        "requested_model": model_key,
        "selected_model_key": resolved_key,
        "selected_model_name": MODEL_REGISTRY[resolved_key]["display_name"],
        "predicted_class": pred_class,
        "predicted_label": CLASS_DISPLAY_NAMES[pred_class],
        "confidence": round(float(probs[pred_idx]) * 100.0, 2),
        "inference_time_ms": elapsed_ms,
        "probabilities": [
            {
                "class": cls,
                "label": CLASS_DISPLAY_NAMES[cls],
                "probability": round(float(probs[i]) * 100.0, 2),
            }
            for i, cls in enumerate(CLASS_NAMES)
        ],
    }


if FRONTEND_DIR.exists():
    @app.get("/")
    def serve_index():
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
