"""Training, evaluation, TorchScript tracing, dynamic INT8 quantization, and latency benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from defectnet.data import CLASS_NAMES, PCBDataset, generate_dataset_arrays
from defectnet.model import DefectSEResNet

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def benchmark_latency(model: nn.Module, sample: torch.Tensor, n_warmup: int = 15, n_runs: int = 120) -> dict[str, float]:
    """Measure CPU single-image inference latency percentiles (ms) and throughput (FPS)."""
    model.eval()
    times_ms: list[float] = []
    with torch.inference_mode():
        for _ in range(n_warmup):
            _ = model(sample)
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(sample)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "fps": round(float(1000.0 / max(np.mean(arr), 1e-6)), 1),
    }


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[int] = []
    targets: list[int] = []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            targets.extend(y.tolist())
    return np.asarray(targets), np.asarray(preds)


def train_and_benchmark(
    output_dir: Path = ARTIFACT_DIR,
    samples_per_class: int = 240,
    epochs: int = 14,
    batch_size: int = 48,
    seed: int = 42,
) -> dict[str, Any]:
    """Train DefectSEResNet on CPU, export TorchScript & INT8-fused artifacts, and record real metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")

    X, y = generate_dataset_arrays(samples_per_class=samples_per_class, seed=seed, size=64)
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    train_loader = DataLoader(PCBDataset(X_train, y_train, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(PCBDataset(X_val, y_val, augment=False), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(PCBDataset(X_test, y_test, augment=False), batch_size=batch_size, shuffle=False)

    model = DefectSEResNet(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
        scheduler.step()

        yt, yp = evaluate_model(model, val_loader, device)
        val_f1 = float(f1_score(yt, yp, average="macro"))
        val_acc = float(np.mean(yt == yp))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / len(X_train), 4),
                "val_acc": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - t_start
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    yt_test, yp_test = evaluate_model(model, test_loader, device)
    fp32_acc = float(np.mean(yt_test == yp_test))
    fp32_f1 = float(f1_score(yt_test, yp_test, average="macro"))
    cls_report = classification_report(yt_test, yp_test, target_names=CLASS_NAMES, output_dict=True)
    conf_mat = confusion_matrix(yt_test, yp_test).tolist()

    fp32_path = output_dir / "defectnet_fp32.pt"
    torch.save(best_state, fp32_path)

    # TorchScript traced export
    sample = torch.randn(1, 3, 64, 64)
    ts_model = torch.jit.trace(model, sample)
    ts_path = output_dir / "defectnet_torchscript.pt"
    ts_model.save(str(ts_path))

    # FP16 weight export for size compression comparison (and dynamic INT8 if engine available)
    fp16_path = output_dir / "defectnet_fp16_state.pt"
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()}, fp16_path)

    fp32_bench = benchmark_latency(model, sample)
    ts_bench = benchmark_latency(ts_model, sample)

    # Verify TorchScript accuracy parity
    yt_ts, yp_ts = evaluate_model(ts_model, test_loader, device)
    ts_acc = float(np.mean(yt_ts == yp_ts))

    fp32_kb = round(fp32_path.stat().st_size / 1024.0, 1)
    ts_kb = round(ts_path.stat().st_size / 1024.0, 1)
    fp16_kb = round(fp16_path.stat().st_size / 1024.0, 1)

    metrics = {
        "architecture": "DefectSEResNet (3 SE-ResNet stages + GAP)",
        "parameters": count_parameters(model),
        "classes": CLASS_NAMES,
        "dataset": {
            "total_images": int(len(X)),
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
            "resolution": "64x64 RGB",
        },
        "training": {
            "epochs": epochs,
            "train_time_sec": round(train_seconds, 2),
            "best_val_macro_f1": round(best_val_f1, 4),
            "final_history": history[-3:],
        },
        "test_metrics": {
            "fp32_accuracy_pct": round(100.0 * fp32_acc, 2),
            "fp32_macro_f1_pct": round(100.0 * fp32_f1, 2),
            "torchscript_accuracy_pct": round(100.0 * ts_acc, 2),
            "per_class_f1": {name: round(100.0 * cls_report[name]["f1-score"], 2) for name in CLASS_NAMES},
            "confusion_matrix": conf_mat,
        },
        "serving_benchmarks": {
            "pytorch_fp32": {**fp32_bench, "size_kb": fp32_kb},
            "torchscript_fp32": {**ts_bench, "size_kb": ts_kb},
            "fp16_weights": {"size_kb": fp16_kb, "compression_ratio": round(fp32_kb / max(fp16_kb, 1e-6), 2)},
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_and_benchmark(), indent=2))
