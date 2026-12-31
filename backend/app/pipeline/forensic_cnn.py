"""RTX 4060 Dual-Stream Forensic Patch Classifier (Apache-2.0, trained locally).

8-channel forensic input per 64x64 patch:
  - RGB image (3ch, normalized [0..1])
  - SRM high-pass noise residuals (3ch: Laplacian, 5x5 SRM-2, KV kernel)
  - Multi-quality ELA diff maps (2ch: JPEG Q90 + JPEG Q75)

Outputs per-window tamper probability heatmap PNG + calibrated anomaly bboxes
in milliseconds on CUDA (RTX 4060 Laptop GPU) or CPU fallback.
"""

from __future__ import annotations

import io
import json
import logging
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from app.pipeline.l2_forensics_plus import extract_srm_channels
from app.schemas import BBox

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"
R3_WEIGHTS_PATH = MODEL_DIR / "round3_model.pt"
R3_LOG_PATH = MODEL_DIR / "rounds_log.json"
V4_WEIGHTS_PATH = MODEL_DIR / "forensic_dualnet_v4.pt"
V4_METRICS_PATH = MODEL_DIR / "forensic_dualnet_v4_metrics.json"
V3_WEIGHTS_PATH = MODEL_DIR / "forensic_cnn_v3.pt"
V3_METRICS_PATH = MODEL_DIR / "forensic_cnn_v3_metrics.json"
WEIGHTS_PATH = MODEL_DIR / "forensic_cnn.pt"
METRICS_PATH = MODEL_DIR / "forensic_cnn_metrics.json"
PATCH_SIZE = 64


def compute_ela_plane(rgb_u8: np.ndarray, quality: int) -> np.ndarray:
    """Single-channel float32 ELA residual plane scaled [0..1]."""
    pil = Image.fromarray(rgb_u8, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    rec = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)
    diff = np.mean(np.abs(rgb_u8.astype(np.float32) - rec), axis=2)
    return np.clip(diff / 20.0, 0.0, 1.0)


def build_8ch_tensor(rgb_u8: np.ndarray) -> np.ndarray:
    """Build [8, H, W] float32 forensic tensor for training or inference."""
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    srm = extract_srm_channels(rgb_u8)
    ela90 = compute_ela_plane(rgb_u8, 90)[..., None]
    ela75 = compute_ela_plane(rgb_u8, 75)[..., None]
    hwc = np.concatenate([rgb_f, srm, ela90, ela75], axis=-1)
    return np.transpose(hwc, (2, 0, 1)).astype(np.float32)


def _create_model():
    import torch.nn as nn

    class ForensicPatchCNN(nn.Module):
        """Lightweight Dual-Stream (RGB + SRM/ELA residual) CNN (~0.45M params)."""

        def __init__(self) -> None:
            super().__init__()
            # Stream A: visual/layout RGB cues (3ch)
            self.rgb_stem = nn.Sequential(
                nn.Conv2d(3, 24, 3, padding=1),
                nn.BatchNorm2d(24),
                nn.GELU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
            )
            # Stream B: SRM noise residuals + multi-Q ELA DCT cues (5ch)
            self.freq_stem = nn.Sequential(
                nn.Conv2d(5, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 48, 3, stride=2, padding=1),
                nn.BatchNorm2d(48),
                nn.GELU(),
            )
            # Fusion trunk
            self.fusion = nn.Sequential(
                nn.Conv2d(80, 96, 3, padding=1),
                nn.BatchNorm2d(96),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(96, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.25),
                nn.Linear(128, 48),
                nn.GELU(),
                nn.Linear(48, 1),
            )

        def forward(self, x):
            rgb = x[:, :3]
            freq = x[:, 3:]
            f_rgb = self.rgb_stem(rgb)
            f_freq = self.freq_stem(freq)
            fused = self.fusion(torch.cat([f_rgb, f_freq], dim=1))
            return self.head(fused).squeeze(-1)

    import torch

    return ForensicPatchCNN()


def _create_dualnet_v5_r3_infer():
    """Exact ResNet34 + SRM/ELA + SE-Gate architecture matching exp_rounds.py Round 3 (0.9811 AUC)."""
    import torch
    import torch.nn as nn
    from torchvision.models import resnet34

    class ForensicDualNetV5(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            rn = resnet34(weights=None)
            self.rgb_net = nn.Sequential(*list(rn.children())[:-1])
            self.freq_net = nn.Sequential(
                nn.Conv2d(5, 48, 3, padding=1),
                nn.BatchNorm2d(48),
                nn.GELU(),
                nn.Conv2d(48, 96, 3, stride=2, padding=1),
                nn.BatchNorm2d(96),
                nn.GELU(),
                nn.Conv2d(96, 160, 3, stride=2, padding=1),
                nn.BatchNorm2d(160),
                nn.GELU(),
                nn.Conv2d(160, 224, 3, stride=2, padding=1),
                nn.BatchNorm2d(224),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
            )
            fdim = 512 + 224
            self.se_gate = nn.Sequential(
                nn.Linear(fdim, 160),
                nn.GELU(),
                nn.Linear(160, fdim),
                nn.Sigmoid(),
            )
            self.embed = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(fdim, 192),
                nn.GELU(),
                nn.Dropout(0.20),
            )
            self.classifier = nn.Linear(192, 1)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rgb = (x[:, :3] - self.mean) / self.std
            fr = self.rgb_net(rgb).flatten(1)
            ff = self.freq_net(x[:, 3:]).flatten(1)
            fused = torch.cat([fr, ff], dim=1)
            return self.classifier(self.embed(fused * (0.5 + self.se_gate(fused)))).squeeze(-1)

    return ForensicDualNetV5()


def _create_dualnet_v4_infer():
    """Exact inference architecture matching scripts/train_forensic_dualnet_v4.py (no ImageNet dl)."""
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18

    class ForensicDualNetV4(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            rn = resnet18(weights=None)
            self.rgb_net = nn.Sequential(*list(rn.children())[:-1])
            self.freq_net = nn.Sequential(
                nn.Conv2d(5, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Conv2d(128, 192, 3, stride=2, padding=1),
                nn.BatchNorm2d(192),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.se_gate = nn.Sequential(
                nn.Linear(704, 128),
                nn.GELU(),
                nn.Linear(128, 704),
                nn.Sigmoid(),
            )
            self.classifier = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(704, 128),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(128, 1),
            )
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rgb = (x[:, :3] - self.mean) / self.std
            fr = self.rgb_net(rgb).flatten(1)
            ff = self.freq_net(x[:, 3:]).flatten(1)
            fused = torch.cat([fr, ff], dim=1)
            return self.classifier(fused * (0.5 + self.se_gate(fused))).squeeze(-1)

    return ForensicDualNetV4()


class ForensicCNNAdapter:
    _lock = threading.Lock()
    _model = None
    _device = "cpu"
    _device_label = "unloaded"
    _arch_label = "unloaded"
    _metrics: dict = {}

    @classmethod
    def _pick_checkpoint(cls) -> tuple[Optional[Path], Optional[Path], str]:
        if R3_WEIGHTS_PATH.is_file():
            return R3_WEIGHTS_PATH, R3_LOG_PATH, "ForensicDualNet v5-R3 (ResNet34+FocalSoftAUC)"
        if V4_WEIGHTS_PATH.is_file():
            return V4_WEIGHTS_PATH, V4_METRICS_PATH, "ForensicDualNet v4.1 (ResNet18+SRM/ELA)"
        if V3_WEIGHTS_PATH.is_file():
            return V3_WEIGHTS_PATH, V3_METRICS_PATH, "ForensicCNN v3 (RealText-V2+Bank)"
        if WEIGHTS_PATH.is_file():
            return WEIGHTS_PATH, METRICS_PATH, "ForensicCNN v2 (Bank Dual-Stream)"
        return None, None, "not trained"

    @classmethod
    def active_model_name(cls) -> str:
        return cls._pick_checkpoint()[2]

    @classmethod
    def get_metrics(cls) -> dict:
        wp, mp, _ = cls._pick_checkpoint()
        if mp and mp.is_file():
            try:
                raw = json.loads(mp.read_text(encoding="utf-8"))
                if wp == R3_WEIGHTS_PATH and "rounds" in raw:
                    r3 = next((r for r in raw["rounds"] if r["round"] == 3), None)
                    r5 = next((r for r in raw["rounds"] if r["round"] == 5), None)
                    r12 = next((r for r in raw["rounds"] if r["round"] == 12), None)
                    r8 = next((r for r in raw["rounds"] if r["round"] == 8), None)
                    if r3:
                        mr = r3["metrics_rt_v2"]
                        return {
                            "heldout_realtext_roc_auc": mr["test_roc_auc"],
                            "heldout_realtext_pr_auc": mr["test_pr_auc"],
                            "test_f1": mr["test_f1"],
                            "test_recall": mr["test_recall"],
                            "test_brier": mr["test_brier"],
                            "r12_val_cv": r12.get("val_5fold_cv_auc") if r12 else None,
                            "r12_f1": r12["metrics_rt_v2"]["at_val_fpr12"]["f1"] if r12 else None,
                            "r12_fpr": r12["metrics_rt_v2"]["at_val_fpr12"]["fpr"] if r12 else None,
                            "r12_brier": r12["metrics_rt_v2"]["test_brier"] if r12 else None,
                            "r8_f1": r8["metrics_rt_v2"]["test_f1"] if r8 else (r5["metrics_rt_v2"]["at_val_fpr15"]["f1"] if r5 else None),
                        }
                return raw
            except Exception:
                return {}
        return {}

    @classmethod
    def status_label(cls) -> str:
        wp, _, name = cls._pick_checkpoint()
        if wp is None:
            return "not trained"
        if cls._model is not None:
            return f"active: {name} ({cls._device_label})"
        m = cls.get_metrics()
        auc = m.get("heldout_realtext_roc_auc") or m.get("test_roc_auc")
        return f"ready: {name} (AUC={auc:.4f})" if auc is not None else f"ready: {name}"

    @classmethod
    def _ensure_loaded(cls) -> bool:
        wp, _, name = cls._pick_checkpoint()
        if wp is None:
            return False
        if cls._model is not None:
            return True
        with cls._lock:
            if cls._model is not None:
                return True
            try:
                import torch

                dev = "cuda" if torch.cuda.is_available() else "cpu"
                if wp == R3_WEIGHTS_PATH:
                    model = _create_dualnet_v5_r3_infer()
                elif wp == V4_WEIGHTS_PATH:
                    model = _create_dualnet_v4_infer()
                else:
                    model = _create_model()
                state = torch.load(wp, map_location=dev, weights_only=True)
                model.load_state_dict(state)
                model.to(dev).eval()
                cls._model = model
                cls._device = dev
                cls._arch_label = name
                cls._device_label = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
                cls._metrics = cls.get_metrics()
                return True
            except Exception as exc:
                logger.warning("Forensic neural detector failed to load (%s): %s", wp.name, exc)
                return False

    @classmethod
    def infer_page(
        cls,
        rgb_u8: np.ndarray,
        page: int,
        application_id: str,
        out_dir: Path,
        *,
        is_raster: bool,
        version_tag: str = "v1",
        stride: int = 48,
        threshold: float = 0.80,
    ) -> tuple[Optional[str], list[tuple[BBox, float]], float, Optional[str]]:
        """Run batched 8-ch patch inference across page -> (heatmap_url, boxes, max_prob, device_label)."""
        if not cls._ensure_loaded():
            return None, [], 0.0, None

        import torch

        h, w, _ = rgb_u8.shape
        # Precompute 8-channel tensor ONCE for the entire page (super fast!)
        full_8ch = build_8ch_tensor(rgb_u8)
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)

        patches: list[np.ndarray] = []
        coords: list[tuple[int, int]] = []
        for y in range(0, max(1, h - PATCH_SIZE + 1), stride):
            for x in range(0, max(1, w - PATCH_SIZE + 1), stride):
                p_gray = gray[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                # Skip solid outer border or empty white margin patches
                if float(np.mean(p_gray > 55)) < 0.85:
                    continue
                if float(np.mean(p_gray < 210)) < 0.025:
                    continue
                patches.append(full_8ch[:, y : y + PATCH_SIZE, x : x + PATCH_SIZE])
                coords.append((x, y))

        if not patches:
            return None, [], 0.0, cls._device_label

        prob_map = np.zeros((h, w), dtype=np.float32)
        count_map = np.zeros((h, w), dtype=np.float32)

        batch_size = 192
        with torch.inference_mode():
            for i in range(0, len(patches), batch_size):
                batch = torch.from_numpy(np.stack(patches[i : i + batch_size], axis=0)).to(cls._device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(cls._device == "cuda")):
                    logits = cls._model(batch)
                probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
                for (px, py), pr in zip(coords[i : i + batch_size], probs):
                    prob_map[py : py + PATCH_SIZE, px : px + PATCH_SIZE] += float(pr)
                    count_map[py : py + PATCH_SIZE, px : px + PATCH_SIZE] += 1.0

        valid = count_map > 0
        prob_map[valid] /= count_map[valid]
        max_prob = float(np.max(prob_map)) if np.any(valid) else 0.0

        # Render RGBA neural probability heatmap PNG
        vis = np.clip(prob_map * 255.0, 0.0, 255.0).astype(np.uint8)
        col_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
        col_rgb = cv2.cvtColor(col_bgr, cv2.COLOR_BGR2RGB)
        alpha = np.clip((prob_map - 0.35) * 320.0, 0.0, 215.0).astype(np.uint8)
        rgba = np.dstack([col_rgb, alpha])
        fname = f"neural_{page}_{version_tag}.png"
        Image.fromarray(rgba, mode="RGBA").save(out_dir / fname, format="PNG")
        heatmap_url = f"/files/{application_id}/{fname}"

        # Emit localized neural detections only above high calibrated threshold
        eff_thresh = threshold if is_raster else 0.90
        hit_mask = (prob_map >= eff_thresh).astype(np.uint8) * 255
        regions: list[tuple[BBox, float]] = []
        if np.any(hit_mask):
            num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(hit_mask, connectivity=8)
            for lbl in range(1, num_lbl):
                lx = int(stats[lbl, cv2.CC_STAT_LEFT])
                ly = int(stats[lbl, cv2.CC_STAT_TOP])
                lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                if lw < 28 or lh < 20:
                    continue
                peak = float(np.max(prob_map[labels == lbl]))
                regions.append(
                    (
                        BBox(page=page, x0=lx / w, y0=ly / h, x1=(lx + lw) / w, y1=(ly + lh) / h),
                        round(peak, 3),
                    )
                )
            regions.sort(key=lambda r: r[1], reverse=True)
            regions = regions[:5]

        return heatmap_url, regions, round(max_prob, 3), cls._device_label
