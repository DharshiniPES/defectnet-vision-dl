"""Unit and API tests for defectnet-vision-dl."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
import torch

from defectnet.api import app
from defectnet.data import CLASS_NAMES, generate_dataset_arrays
from defectnet.model import DefectSEResNet, compute_gradcam


def test_dataset_shapes_and_balance() -> None:
    X, y = generate_dataset_arrays(samples_per_class=4, seed=9, size=64)
    assert X.shape == (4 * len(CLASS_NAMES), 64, 64, 3)
    assert X.min() >= 0.0 and X.max() <= 1.0
    assert set(y.tolist()) == set(range(len(CLASS_NAMES)))


def test_seresnet_forward_and_gradcam() -> None:
    model = DefectSEResNet(num_classes=len(CLASS_NAMES))
    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, len(CLASS_NAMES))

    cam = compute_gradcam(model, x[:1], target_class=1)
    assert cam.shape == (64, 64)
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0


def test_api_health_and_predict_contract() -> None:
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert len(h.json()["classes"]) == 6

    arr = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    resp = client.post("/predict?include_gradcam=true", files={"file": ("pcb.png", buf.getvalue(), "image/png")})
    if resp.status_code == 200:
        data = resp.json()
        assert data["predicted_class"] in CLASS_NAMES
        assert 0.0 <= data["confidence"] <= 1.0
        assert "gradcam_overlay_png_b64" in data
