"""
FastAPI backend for the Residual MS-ZCP U-Net breast ultrasound segmenter.

Run locally (from the project root):
    uvicorn api.main:app --reload --port 8000
Then open http://localhost:8000  (frontend)  or  http://localhost:8000/docs  (API docs)
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.inference import BadImage, ModelNotLoaded, Segmenter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
WEIGHTS_PATH = os.getenv("MODEL_PATH", str(ROOT / "weights" / "residual_ms_zcp.weights.h5"))
MAX_UPLOAD_MB = 10

segmenter = Segmenter()
_predict_lock = threading.Lock()  # Keras predict is not guaranteed thread-safe

# Results reported in the training notebook (validation split + per-class).
MODEL_INFO = {
    "name": "Residual Multi-Scale ZCP U-Net",
    "task": "Breast ultrasound lesion segmentation",
    "input": "128 x 128 grayscale",
    "parameters": 12_916_593,
    "training": {
        "loss": "Binary cross-entropy + Dice (hybrid)",
        "optimizer": "Adam",
        "epochs_max": 100,
        "batch_size": 16,
        "augmentation": "90 degree rotation",
        "train_images": 2494,
        "val_images": 312,
    },
    "metrics": {
        "overall_val": {"dice": 0.9277, "iou": 0.8658, "accuracy": 0.9881},
        "malignant": {"dice": 0.9514, "iou": 0.9074, "accuracy": 0.9853},
        "benign": {"dice": 0.9525, "iou": 0.9095, "accuracy": 0.9936},
        "normal": {"dice": 0.0316, "iou": 0.0316, "accuracy": 0.9996},
    },
    "components": [
        "Multi-scale convolution block (3x3, 5x5, 7x7, dilated 3x3)",
        "Residual blocks with 1x1 projection shortcut",
        "ZCP attention: channel attention + Z-pool spatial attention",
        "U-Net encoder/decoder with skip connections",
    ],
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    segmenter.load(WEIGHTS_PATH)
    yield


app = FastAPI(
    title="Breast Ultrasound Lesion Segmentation API",
    version="1.0.0",
    description="Residual Multi-Scale ZCP U-Net. Research/educational use only — not a medical device.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ API
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": segmenter.ready,
        "weights_path": segmenter.weights_path,
        "error": segmenter.load_error,
    }


@app.get("/api/model-info")
def model_info():
    return MODEL_INFO


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(..., description="Ultrasound image (PNG/JPG/BMP)"),
    threshold: float = Form(0.5, ge=0.05, le=0.95),
):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max {MAX_UPLOAD_MB} MB.")
    try:
        with _predict_lock:
            result = segmenter.predict(data, threshold=threshold)
    except ModelNotLoaded as e:
        raise HTTPException(503, str(e))
    except BadImage as e:
        raise HTTPException(400, str(e))
    out = asdict(result)
    out["filename"] = file.filename
    return out


# ------------------------------------------------------------------ frontend
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND_DIR / "index.html")
