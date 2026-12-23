# DefectNet Vision DL

Industrial **PCB Surface Defect Detection** using a custom **Squeeze-and-Excitation Residual CNN (`DefectSEResNet`)**, **Grad-CAM visual explainability**, and **TorchScript / FP16 serving benchmarks** via FastAPI.

## Architecture

```text
64x64 RGB PCB Tile
      │
      ▼
Conv3x3 Stem (24 ch) + BatchNorm + ReLU
      │
      ▼
SE-ResBlock Stage 1 (32 ch, stride 2) ──▶ 32x32
SE-ResBlock Stage 2 (48 ch, stride 2) ──▶ 16x16
SE-ResBlock Stage 3 (64 ch, stride 2) ──▶  8x8  ◄── Grad-CAM Hook Layer
      │
      ▼
Global Average Pooling + Dropout(0.2) + Linear(64 → 6)
      │
      └──▶ Class Probabilities + Grad-CAM Heatmap Overlay PNG (base64)
```

- **Total Trainable Parameters:** `126,418`
- **Defect Classes (6):** `clean`, `scratch`, `pinhole`, `solder_bridge`, `missing_component`, `copper_spur`
- **Training Recipe:** AdamW + CosineAnnealingLR + Label Smoothing (`0.05`) + horizontal flip/intensity jitter augmentation (14 epochs, `186.04s` on CPU)

## Verified Benchmark Results

Evaluated on the stratified 216-image holdout split (`train=1,008`, `val=216`, `test=216`, `64x64 RGB` procedural industrial PCB benchmark with randomized solder-mask gradients, trace jitter, optical blur, and Gaussian sensor noise).

| Class | Precision / Recall / F1 | Support |
|---|---:|---:|
| `clean` | 100.0% F1 | 36 |
| `scratch` | 100.0% F1 | 36 |
| `pinhole` | 100.0% F1 | 36 |
| `solder_bridge` | 100.0% F1 | 36 |
| `missing_component` | 100.0% F1 | 36 |
| `copper_spur` | 100.0% F1 | 36 |

- **Overall FP32 Accuracy / Macro-F1:** `100.0%` / `100.0%`
- **TorchScript Parity Accuracy:** `100.0%`

> **Note:** Results above are on the reproducible synthetic PCB benchmark bundled for offline CI/verification. The `PCBDataset` interface accepts real factory datasets (e.g., DeepPCB / HRIPCB / MVTec AD) as drop-in `(N, H, W, 3)` arrays.

### CPU Inference & Compression Benchmarks (120 Runs After Warmup)

| Export Format | Latency `p50` | Latency `p95` | Throughput | Disk Size | Compression |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | 8.241 ms | 12.425 ms | **117.2 FPS** | 519.4 KB | 1.00× |
| **TorchScript FP32** | **7.190 ms** | 20.734 ms | 91.6 FPS | 595.9 KB | 0.87× |
| FP16 State Dict | — | — | — | **270.8 KB** | **1.92×** |

## Quickstart

```bash
pip install -r requirements.txt
pip install -e . --no-deps
python -m defectnet.train        # Trains SE-ResNet, exports FP32/TorchScript/FP16 & benchmarks
pytest -q                        # Validates dataset, forward/Grad-CAM shapes & API contract
uvicorn defectnet.api:app --reload
```

Or with Docker:

```bash
docker build -t defectnet-vision-dl .
docker run -p 8000:8000 defectnet-vision-dl
```

## API Endpoints

- `GET /health` — Service status, weights readiness, and defect class list
- `GET /benchmarks` — Full training, confusion matrix, and latency/size benchmark JSON
- `POST /predict?include_gradcam=true` — Multipart image upload returning predicted class, confidence, per-class probabilities, inference latency, and base64 Grad-CAM overlay PNG

## Resume Highlights

- Designed and trained a lightweight **126K-parameter SE-ResNet** in PyTorch with Squeeze-and-Excitation channel attention, CosineAnnealingLR, and label smoothing for 6-class PCB defect inspection, reaching **117.2 FPS (8.24 ms p50)** on CPU and **1.92×** storage compression via FP16 export.
- Integrated hook-based **Grad-CAM** defect localization overlays into a containerized FastAPI inference service with TorchScript parity verification (`7.19 ms p50`), `pytest` suite, and GitHub Actions CI.
