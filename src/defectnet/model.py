"""Compact Squeeze-and-Excitation Residual CNN (SE-ResNet) + Grad-CAM explainability."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SEResBlock(nn.Module):
    """Residual block with BatchNorm, SiLU/ReLU, and SE channel attention."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.shortcut: nn.Module
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = F.relu(out + self.shortcut(x), inplace=True)
        return out


class DefectSEResNet(nn.Module):
    """Lightweight industrial PCB defect classifier (~130K parameters, fast CPU serving)."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stage1 = SEResBlock(24, 32, stride=2)  # 32x32
        self.stage2 = SEResBlock(32, 48, stride=2)  # 16x16
        self.stage3 = SEResBlock(48, 64, stride=2)  # 8x8
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.20)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.classifier(x)


def compute_gradcam(model: DefectSEResNet, input_tensor: torch.Tensor, target_class: int | None = None) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM heatmap over the final residual stage."""
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_module: nn.Module, _grad_in: tuple, grad_out: tuple) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = model.stage3.register_forward_hook(fwd_hook)
    h_bwd = model.stage3.register_full_backward_hook(bwd_hook)
    try:
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = model(x)
        cls_idx = int(torch.argmax(logits, dim=1).item()) if target_class is None else target_class
        score = logits[0, cls_idx]
        model.zero_grad()
        score.backward()

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]  # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0))
        cam_np = cam.cpu().numpy()
        cam_np = cam_np / (cam_np.max() + 1e-8)
        cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize(
            (input_tensor.shape[-1], input_tensor.shape[-2]), resample=Image.BILINEAR
        )
        return np.asarray(cam_img, dtype=np.float32) / 255.0
    finally:
        h_fwd.remove()
        h_bwd.remove()


def overlay_gradcam_base64(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> str:
    """Blend RGB [0, 1] image with jet colormap Grad-CAM overlay and return base64 PNG."""
    cmap = matplotlib.colormaps["jet"]
    colored = cmap(heatmap)[..., :3]
    blended = np.clip((1.0 - alpha) * rgb_image + alpha * colored, 0.0, 1.0)
    pil = Image.fromarray((blended * 255).astype(np.uint8), mode="RGB").resize((256, 256), Image.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
