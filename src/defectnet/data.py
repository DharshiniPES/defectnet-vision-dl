"""Procedural 6-class industrial PCB surface defect dataset generator (RGB 64x64)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch.utils.data import Dataset

CLASS_NAMES: list[str] = [
    "clean",
    "scratch",
    "pinhole",
    "solder_bridge",
    "missing_component",
    "copper_spur",
]


def _render_base_pcb(rng: np.random.Generator, size: int = 64) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Render a realistic PCB tile with solder mask gradient, copper traces, pads, and SMD body."""
    base_r = int(rng.integers(14, 30))
    base_g = int(rng.integers(68, 102))
    base_b = int(rng.integers(32, 52))
    arr = np.zeros((size, size, 3), dtype=np.float32)

    yy, xx = np.mgrid[0:size, 0:size]
    gx = (xx / size - rng.uniform(0.2, 0.8)) * rng.uniform(-14, 14)
    gy = (yy / size - rng.uniform(0.2, 0.8)) * rng.uniform(-14, 14)
    arr[..., 0] = base_r + gx + gy
    arr[..., 1] = base_g + gx + gy
    arr[..., 2] = base_b + gx + gy
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    trace_color = (
        int(rng.integers(45, 72)),
        int(rng.integers(122, 158)),
        int(rng.integers(58, 86)),
    )
    pad_color = (
        int(rng.integers(195, 228)),
        int(rng.integers(170, 200)),
        int(rng.integers(85, 118)),
    )

    # Parallel horizontal copper traces
    trace_ys = [12, 24, 40, 52]
    for y in trace_ys:
        jitter = int(rng.integers(-2, 3))
        draw.line([(0, y + jitter), (size, y + jitter)], fill=trace_color, width=2)

    # Vertical connector bus
    vx = int(rng.integers(18, 24))
    draw.line([(vx, 0), (vx, size)], fill=trace_color, width=2)

    # Two pairs of adjacent solder pads (useful for solder bridge & missing component)
    pads = [
        (36, 18, 44, 24),
        (36, 28, 44, 34),
        (10, 36, 16, 44),
        (22, 36, 28, 44),
    ]
    for x0, y0, x1, y1 in pads:
        jx = int(rng.integers(-1, 2))
        jy = int(rng.integers(-1, 2))
        draw.rectangle([x0 + jx, y0 + jy, x1 + jx, y1 + jy], fill=pad_color)

    # Mounted dark SMD resistor across pads (unless missing_component removes it)
    smd_box = (36, 22, 44, 30)
    draw.rectangle(smd_box, fill=(38, 40, 44), outline=(180, 182, 186))
    return img, pads


def render_pcb_sample(label: int, rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """Render a single PCB sample with the specified defect class."""
    img, pads = _render_base_pcb(rng, size=size)
    draw = ImageDraw.Draw(img)

    if label == 1:  # scratch: bright metallic diagonal scrape across board
        x0 = int(rng.integers(4, 22))
        y0 = int(rng.integers(4, 22))
        x1 = int(rng.integers(40, 60))
        y1 = int(rng.integers(38, 60))
        if rng.random() < 0.5:
            x0, x1 = x1, x0
        col = (int(rng.integers(215, 250)), int(rng.integers(210, 240)), int(rng.integers(170, 210)))
        draw.line([(x0, y0), (x1, y1)], fill=col, width=int(rng.integers(2, 3)))

    elif label == 2:  # pinhole: cluster of dark circular voids on mask/traces
        n_holes = int(rng.integers(2, 4))
        for _ in range(n_holes):
            cx = int(rng.integers(10, 54))
            cy = int(rng.integers(10, 54))
            r = int(rng.integers(3, 6))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(8, 10, 12), outline=(170, 145, 75))

    elif label == 3:  # solder_bridge: bright silver solder blob bridging adjacent pads
        if rng.random() < 0.5:
            x0, y0, x1, y1 = 14, 35, 24, 45
        else:
            x0, y0, x1, y1 = 35, 19, 45, 33
        col = (int(rng.integers(205, 238)), int(rng.integers(210, 242)), int(rng.integers(220, 248)))
        draw.ellipse([x0, y0, x1, y1], fill=col, outline=(145, 152, 160))

    elif label == 4:  # missing_component: exposed empty copper/dark substrate where SMD belongs
        draw.rectangle([34, 17, 46, 35], fill=(22, 62, 34))
        draw.rectangle([36, 18, 44, 23], fill=(165, 118, 56))
        draw.rectangle([36, 29, 44, 34], fill=(165, 118, 56))
        draw.line([(36, 24), (44, 28)], fill=(120, 35, 35), width=1)

    elif label == 5:  # copper_spur: jagged protruding whisker extending from a trace
        y_base = int(rng.choice([12, 24, 40, 52]))
        x_base = int(rng.integers(14, 48))
        direction = int(rng.choice([-1, 1]))
        length = int(rng.integers(10, 17))
        dx = int(rng.integers(-6, 7))
        spur_col = (int(rng.integers(185, 225)), int(rng.integers(145, 185)), int(rng.integers(68, 98)))
        draw.polygon(
            [
                (x_base - 3, y_base),
                (x_base + 3, y_base),
                (x_base + dx, y_base + direction * length),
            ],
            fill=spur_col,
        )

    # Mild optical blur + realistic camera sensor noise
    if rng.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.7))))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    noise = rng.normal(0.0, float(rng.uniform(0.015, 0.045)), arr.shape)
    contrast = float(rng.uniform(0.88, 1.12))
    brightness = float(rng.uniform(-0.05, 0.05))
    arr = np.clip((arr - 0.5) * contrast + 0.5 + brightness + noise, 0.0, 1.0)
    return arr.astype(np.float32)


def generate_dataset_arrays(
    samples_per_class: int = 260,
    seed: int = 42,
    size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate balanced (N, H, W, 3) images and integer labels."""
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    labels: list[int] = []
    for cls_idx in range(len(CLASS_NAMES)):
        for _ in range(samples_per_class):
            images.append(render_pcb_sample(cls_idx, rng, size=size))
            labels.append(cls_idx)
    X = np.stack(images, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


class PCBDataset(Dataset):
    """PyTorch Dataset returning (C, H, W) float tensors with optional light augmentation."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = images
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].copy()
        if self.augment:
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=1).copy()  # horizontal flip
            # Random small intensity jitter
            img = np.clip(img * np.random.uniform(0.92, 1.08), 0.0, 1.0)
        tensor = torch.from_numpy(img.transpose(2, 0, 1)).float()
        return tensor, torch.tensor(self.labels[idx], dtype=torch.long)
