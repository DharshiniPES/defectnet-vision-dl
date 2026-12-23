"""FastAPI serving layer for PCB defect classification with Grad-CAM overlays."""

from __future__ import annotations

import io
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
import torch
import torch.nn.functional as F

from defectnet.data import CLASS_NAMES
from defectnet.model import DefectSEResNet, compute_gradcam, overlay_gradcam_base64

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "defectnet_fp32.pt"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

app = FastAPI(
    title="DefectNet Vision DL API",
    version="1.0.0",
    description="Industrial PCB defect classification with SE-ResNet & Grad-CAM explainability.",
)

_model: DefectSEResNet | None = None


def get_model() -> DefectSEResNet:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Weights missing. Run `python -m defectnet.train`.")
        model = DefectSEResNet(num_classes=len(CLASS_NAMES))
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        model.eval()
        _model = model
    return _model


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "weights_ready": MODEL_PATH.exists(), "classes": CLASS_NAMES}


@app.get("/benchmarks")
def benchmarks() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="Metrics not generated yet.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/predict")
async def predict(file: UploadFile = File(...), include_gradcam: bool = True) -> dict[str, Any]:
    model = get_model()
    raw_bytes = await file.read()
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((64, 64))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    rgb = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float()

    t0 = time.perf_counter()
    with torch.inference_mode():
        probs = F.softmax(model(tensor), dim=1)[0].numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs))
    response: dict[str, Any] = {
        "predicted_class": CLASS_NAMES[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "is_defective": pred_idx != 0,
        "latency_ms": round(latency_ms, 3),
        "probabilities": {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)},
    }
    if include_gradcam:
        heatmap = compute_gradcam(model, tensor, target_class=pred_idx)
        response["gradcam_overlay_png_b64"] = overlay_gradcam_base64(rgb, heatmap)
    return response
