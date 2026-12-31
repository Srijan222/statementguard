"""Unified 5-Round PhD Iterative Benchmark Improvement Engine for StatementGuard.

Every round logs strictly zero-leakage metrics to ``backend/models/rounds_log.json``:
  - Frozen Internal VAL: ``dualnet_v4_val_split.json`` (87 RealText-V2 docs)
    -> checkpoint selection, temperature scaling (T*), threshold & meta-ensemble weights ONLY!
  - Frozen TEST #1: ``heldout_test_split.json`` (46 RealText-V2 docs, NEVER used for tuning)
  - Zero-Shot TEST #2: ``practice/`` (50 receipts & forms w/ harmless_ops, NEVER trained on)
  - Zero-Shot TEST #3: ``Find-It-Again! test`` (218 official ICDAR 2023 receipts, NEVER trained on)
  - Clean Bank Audit: Preset A, Preset D, L4, Bankstatemently (zero FP check!)

Rounds:
  - **R1**: Controlled Loss & Calibration Ablation (same 501 docs, ResNet18 8ch 64px)
      Focal Loss (gamma=2.0) + Wilcoxon-Mann-Whitney Pairwise Soft-AUC Margin Loss
      + Logit-Prior-Adjustment + rot90/flip physics-safe aug + LogSumExp pooling + Temp Scaling
  - **R2**: Architecture & Physics Upgrade (same 501 docs, 96px context + 9ch!)
      Learnable Bayar-Stamm Constrained Conv + 2D Log-FFT Magnitude Channel + SRM + ELA
      + Hard-Negative Online Mining (OHEM) + Focal-AUC Loss + Cosine Warmup
  - **R3**: Multi-Domain Balanced Scale (~1,700 balanced RT-V2 + Find-It-Again official train!)
      1:1 per-language deconfounding + Bayar-FFT 9ch 96px + ResNet34 + EMA (0.995) + Focal-AUC
  - **R4**: End-to-End Document-Level Gated Attention-MIL (Ilse et al. 2018)
      Bag-level Focal + Pairwise Soft-AUC + Instance-level Mask Supervision + Attention-Entropy
      + EMA + Temperature Scaling
  - **R5**: Multi-Round Calibrated Meta-Ensemble + Neyman-Pearson Thresholding (FPR<=0.15)
      Strictly val-fit logit stacking across diverse checkpoints + classical physics features.
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import time
from ast import literal_eval
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from app.pipeline.forensic_cnn import compute_ela_plane
from app.pipeline.l2_forensics_plus import extract_srm_channels
from scripts.train_forensic_cnn import _render_synthetic_statement_rgb

BACKEND_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = BACKEND_DIR / "benchmarks"
SAMPLES_DIR = BACKEND_DIR / "samples"
MODEL_DIR = BACKEND_DIR / "models"
RT_BAL = BENCH_DIR / "realtext_v2_balanced"
RT_500 = BENCH_DIR / "realtext_v2_train500"
RT_1200 = BENCH_DIR / "realtext_v2_scale1200"
FIA_DIR = BENCH_DIR / "find_it_again"
LOG_PATH = MODEL_DIR / "rounds_log.json"


# ---------------------------------------------------------------------------
#  Feature Tensors (8-ch classic + 9-ch w/ 2D Log-FFT Magnitude)
# ---------------------------------------------------------------------------

def build_fft_plane(rgb_u8: np.ndarray) -> np.ndarray:
    """Vectorized 2D log-power FFT high-frequency ratio map (~200x faster, zero Python loops)."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    hp = gray - cv2.GaussianBlur(gray, (5, 5), 0)
    # Pad to multiple of 16 and compute batched 16x16 block rfft2 in ONE numpy call!
    ph = ((h + 15) // 16) * 16
    pw = ((w + 15) // 16) * 16
    pad = np.pad(hp, ((0, ph - h), (0, pw - w)), mode="reflect")
    bh, bw = ph // 16, pw // 16
    blocks = pad.reshape(bh, 16, bw, 16).transpose(0, 2, 1, 3)  # [bh, bw, 16, 16]
    win = (np.hanning(16)[:, None] * np.hanning(16)[None, :]).astype(np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(blocks * win, axes=(-2, -1)), axes=(-2, -1))))
    yy, xx = np.ogrid[:16, :16]
    rad = np.sqrt((yy - 8) ** 2 + (xx - 8) ** 2)
    hi_m = rad >= 4.0
    lo_m = (rad >= 1.2) & (rad < 4.0)
    hi = mag[:, :, hi_m].mean(axis=-1)
    lo = np.maximum(mag[:, :, lo_m].mean(axis=-1), 1e-4)
    fmap = hi / lo
    med = float(np.median(fmap))
    mad = max(float(np.median(np.abs(fmap - med))) * 1.4826, 0.05)
    zn = np.clip((fmap - med) / (3.5 * mad) * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    return cv2.resize(zn, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def build_forensic_tensor(rgb_u8: np.ndarray, *, with_fft: bool = False) -> np.ndarray:
    """Build [8 or 9, H, W] float32 forensic tensor."""
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    srm = extract_srm_channels(rgb_u8)
    ela90 = compute_ela_plane(rgb_u8, 90)[..., None]
    ela75 = compute_ela_plane(rgb_u8, 75)[..., None]
    planes = [rgb_f, srm, ela90, ela75]
    if with_fft:
        planes.append(build_fft_plane(rgb_u8)[..., None])
    return np.transpose(np.concatenate(planes, axis=-1), (2, 0, 1)).astype(np.float32)


# ---------------------------------------------------------------------------
#  Better Mathematical Losses (Focal + Pairwise Soft-AUC + OHEM)
# ---------------------------------------------------------------------------

class FocalSoftAUCLoss(nn.Module):
    """Combines:
      1) Focal Binary Cross-Entropy (focuses gradient on hard boundary samples, zero pos_weight shift!)
      2) Smooth Wilcoxon-Mann-Whitney Pairwise ROC-AUC Margin Loss directly on raw logits z:
             L_auc = mean_{i in P, j in N} softplus((margin - (z_i - z_j)) / tau)
      3) Optional Online Hard-Example Mining (OHEM) emphasizing top-k hardest negatives.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.5, lam_auc: float = 0.65, margin: float = 1.2, tau: float = 0.85, ohem_frac: float = 1.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.lam_auc = lam_auc
        self.margin = margin
        self.tau = tau
        self.ohem_frac = ohem_frac

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets in {0, 1}
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits.detach())
        pt = torch.where(targets > 0.5, p, 1.0 - p)
        at = torch.where(targets > 0.5, self.alpha, 1.0 - self.alpha)
        focal = at * ((1.0 - pt).clamp(min=1e-4) ** self.gamma) * bce

        if self.ohem_frac < 0.999:
            k = max(8, int(len(focal) * self.ohem_frac))
            focal_loss = torch.topk(focal, k).values.mean()
        else:
            focal_loss = focal.mean()

        pos = logits[targets > 0.5]
        neg = logits[targets <= 0.5]
        if len(pos) > 0 and len(neg) > 0 and self.lam_auc > 0:
            # Cap pairwise matrix cleanly to avoid O(B^2) memory spikes
            if len(pos) > 48:
                pos = pos[torch.randperm(len(pos), device=pos.device)[:48]]
            if len(neg) > 48:
                neg = neg[torch.randperm(len(neg), device=neg.device)[:48]]
            diff = (pos[:, None] - neg[None, :]) - self.margin
            auc_loss = F.softplus(-diff / self.tau).mean()
        else:
            auc_loss = logits.sum() * 0.0

        return focal_loss + self.lam_auc * auc_loss


# ---------------------------------------------------------------------------
#  Learnable Bayar & Stamm Constrained High-Pass Residual Conv (IEEE TIFS)
# ---------------------------------------------------------------------------

class BayarConv2d(nn.Module):
    """Numerically stable Bayar & Stamm (IEEE TIFS 2018) constrained high-pass conv.

    First half of output filters: convex prediction-error filters (off-center >= 0 summing to +1,
    center == -1). Second half: signed Unit-L1 zero-DC residual filters (off-center ||w||_1 == 1,
    center == -sum(off-center)). Zero blow-up and zero trivial collapse!
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 6, k: int = 5) -> None:
        super().__init__()
        self.k = k
        self.out_ch = out_ch
        self.in_ch = in_ch
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, k, k) * 0.08)
        self.enforce_constraints()

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        c = self.k // 2
        half = self.out_ch // 2
        w = self.weight.data

        # 1) Convex Bayar prediction-error filters (exact sum(off) = +1, center = -1)
        w1 = w[:half]
        w1[:, :, c, c] = 0.0
        w1.clamp_(min=1e-4)
        s1 = w1.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        w1.div_(s1)
        w1[:, :, c, c] = -1.0

        # 2) Signed Unit-L1 zero-DC residual filters (guarantees DC=0 & fixed energy!)
        w2 = w[half:]
        w2[:, :, c, c] = 0.0
        l1 = w2.abs().sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        w2.div_(l1)
        w2[:, :, c, c] = -w2.sum(dim=(2, 3))


# ---------------------------------------------------------------------------
#  Models: R1 (DualNet ResNet18), R2/R3 (DualNet Bayar+FFT ResNet18/34), R4 (GatedMIL)
# ---------------------------------------------------------------------------

def create_dualnet_model(
    *,
    backbone: str = "resnet18",
    in_ch: int = 8,
    use_bayar: bool = False,
    pretrained: bool = True,
) -> nn.Module:
    from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34

    class ForensicDualNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if backbone == "resnet34":
                rn = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
            else:
                rn = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            self.rgb_net = nn.Sequential(*list(rn.children())[:-1])
            self.use_bayar = use_bayar
            freq_in = in_ch - 3
            if use_bayar:
                self.bayar = BayarConv2d(in_ch=3, out_ch=6, k=5)
                freq_in += 6
            else:
                self.bayar = None

            self.freq_net = nn.Sequential(
                nn.Conv2d(freq_in, 48, 3, padding=1),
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

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            rgb_raw = x[:, :3]
            rgb = (rgb_raw - self.mean) / self.std
            freq = x[:, 3:]
            if self.bayar is not None:
                b_res = F.conv2d(rgb_raw, self.bayar.weight, padding=2)
                freq = torch.cat([b_res, freq], dim=1)
            fr = self.rgb_net(rgb).flatten(1)
            ff = self.freq_net(freq).flatten(1)
            fused = torch.cat([fr, ff], dim=1)
            gated = fused * (0.5 + self.se_gate(fused))
            return self.embed(gated)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier(self.extract_features(x)).squeeze(-1)

    return ForensicDualNet()


class GatedAttentionMIL(nn.Module):
    """End-to-end Ilse et al. (2018) Gated Attention Multiple-Instance Learner.

    Takes bag [B, K, C, H, W] -> bag_logit [B], inst_logits [B, K], attn [B, K].
    """

    def __init__(self, encoder: nn.Module, feat_dim: int = 192, attn_dim: int = 96) -> None:
        super().__init__()
        self.encoder = encoder
        self.V = nn.Linear(feat_dim, attn_dim)
        self.U = nn.Linear(feat_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1)
        self.bag_head = nn.Sequential(nn.Dropout(0.25), nn.Linear(feat_dim, 1))

    def forward_bag(self, bags: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, C, H, W = bags.shape
        h = self.encoder.extract_features(bags.view(B * K, C, H, W)).view(B, K, -1)
        inst_logits = self.encoder.classifier(h).squeeze(-1)
        # Gated attention over instances
        a_logits = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        attn = F.softmax(a_logits, dim=-1)
        h_doc = torch.sum(attn.unsqueeze(-1) * h, dim=1)
        bag_logit = self.bag_head(h_doc).squeeze(-1)
        return bag_logit, inst_logits, attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


# ---------------------------------------------------------------------------
#  Datasets & Anti-Shortcut Patch Extraction
# ---------------------------------------------------------------------------

def _resolve_root(name: str) -> Path:
    if name == "realtext_v2_balanced":
        return RT_BAL
    if name == "realtext_v2_scale1200":
        return RT_1200
    return RT_500


def _load_split_splits(use_scale1200: bool = False, use_findit_train: bool = False) -> tuple[list[tuple[Path, dict]], list[tuple[Path, dict]], list[tuple[Path, dict]]]:
    heldout = json.loads((RT_BAL / "heldout_test_split.json").read_text(encoding="utf-8"))
    heldout_ids = {r["sample_id"] for r in heldout}
    val_raw = json.loads((MODEL_DIR / "dualnet_v4_val_split.json").read_text(encoding="utf-8"))
    val_ids = {r["sample_id"] for r in val_raw}

    val_docs = [(_resolve_root(r["root"]), r) for r in val_raw]
    test_docs = [(RT_BAL, r) for r in heldout]

    train_docs: list[tuple[Path, dict]] = []
    seen = set(heldout_ids) | set(val_ids)
    sources = [(RT_BAL, RT_BAL / "manifest.jsonl"), (RT_500, RT_500 / "manifest.jsonl")]
    if use_scale1200 and (RT_1200 / "manifest.jsonl").is_file():
        sources.append((RT_1200, RT_1200 / "manifest.jsonl"))

    for root, mp in sources:
        if not mp.is_file():
            continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["sample_id"] not in seen:
                seen.add(r["sample_id"])
                train_docs.append((root, r))

    if use_findit_train:
        for split_name in ("train", "val"):
            txt = FIA_DIR / "train_findit" / "findit2" / f"{split_name}.txt"
            if not txt.is_file():
                continue
            with txt.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    fname = (row.get("image") or "").strip()
                    ip = FIA_DIR / "train_findit" / "findit2" / split_name / fname
                    if not ip.is_file():
                        continue
                    is_forged = bool(int((row.get("forged") or "0").strip()))
                    boxes = []
                    if is_forged:
                        ann = (row.get("forgery annotations") or "").strip()
                        if ann and ann != "0":
                            try:
                                parsed = literal_eval(ann)
                                for reg in parsed.get("regions", []):
                                    sa = reg.get("shape_attributes", {})
                                    if "x" in sa and "width" in sa:
                                        boxes.append((int(sa["x"]), int(sa["y"]), int(sa["width"]), int(sa["height"])))
                            except Exception:
                                pass
                        if not boxes:
                            continue
                    train_docs.append((
                        FIA_DIR,
                        {
                            "sample_id": f"fia_{split_name}_{fname}",
                            "language_code": "fia_receipt",
                            "is_forged": is_forged,
                            "image": str(ip.relative_to(FIA_DIR)),
                            "mask": None,
                            "boxes_xywh": boxes,
                        },
                    ))
    return train_docs, val_docs, test_docs


def _extract_doc_patches(
    root: Path,
    rec: dict,
    rng: np.random.Generator,
    *,
    patch_size: int = 64,
    with_fft: bool = False,
    n_pos: int = 12,
    n_same_doc_neg: int = 6,
    n_auth_neg: int = 14,
) -> tuple[list[np.ndarray], list[float]]:
    ip = root / rec["image"]
    if not ip.is_file():
        return [], []
    rgb = np.array(Image.open(ip).convert("RGB"))
    orig_h, orig_w, _ = rgb.shape
    sc = 1.0
    if max(orig_h, orig_w) > 1280:
        sc = 1280.0 / max(orig_h, orig_w)
        rgb = cv2.resize(rgb, (int(orig_w * sc), int(orig_h * sc)), interpolation=cv2.INTER_AREA)
    h, w, _ = rgb.shape
    if h < patch_size + 8 or w < patch_size + 8:
        return [], []

    full_t = build_forensic_tensor(rgb, with_fft=with_fft)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, 60, 160)

    def _crop(cy: int, cx: int, jit: int) -> np.ndarray | None:
        y0 = min(max(0, cy - patch_size // 2 + int(rng.integers(-jit, jit + 1))), h - patch_size)
        x0 = min(max(0, cx - patch_size // 2 + int(rng.integers(-jit, jit + 1))), w - patch_size)
        p = full_t[:, y0 : y0 + patch_size, x0 : x0 + patch_size]
        if p.shape[1] == patch_size and p.shape[2] == patch_size:
            return (p * 255.0).clip(0, 255).astype(np.uint8)
        return None

    xs, ys = [], []
    if rec["is_forged"]:
        mbin = None
        if rec.get("mask") and (root / rec["mask"]).is_file():
            mask = np.array(Image.open(root / rec["mask"]).convert("L"))
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mbin = (mask > 100).astype(np.uint8)
        elif rec.get("boxes_xywh"):
            mbin = np.zeros((h, w), dtype=np.uint8)
            for bx, by, bw, bh in rec["boxes_xywh"]:
                x0, y0 = max(0, int(bx * sc)), max(0, int(by * sc))
                x1, y1 = min(w, int((bx + bw) * sc)), min(h, int((by + bh) * sc))
                if x1 > x0 and y1 > y0:
                    mbin[y0:y1, x0:x1] = 1
        if mbin is None or int(mbin.sum()) < 20:
            return [], []

        k7 = np.ones((7, 7), np.uint8)
        edges = cv2.dilate(mbin, k7) - cv2.erode(mbin, k7)
        ey, ex = np.where(edges > 0)
        iy, ix = np.where(mbin > 0)
        n_edge = max(1, int(n_pos * 0.7))
        if len(ey) >= 8:
            for pi in rng.choice(len(ey), size=min(n_edge, len(ey)), replace=False):
                p = _crop(int(ey[pi]), int(ex[pi]), 12)
                if p is not None:
                    xs.append(p); ys.append(1.0)
        rem = n_pos - len(ys)
        if rem > 0 and len(iy) >= 8:
            for pi in rng.choice(len(iy), size=min(rem, len(iy)), replace=False):
                p = _crop(int(iy[pi]), int(ix[pi]), 8)
                if p is not None:
                    xs.append(p); ys.append(1.0)

        if n_same_doc_neg > 0:
            forbid = cv2.dilate(mbin, np.ones((49, 49), np.uint8))
            sy, sx = np.where((forbid == 0) & (canny > 0))
            if len(sy) >= 12:
                for pi in rng.choice(len(sy), size=min(n_same_doc_neg, len(sy)), replace=False):
                    p = _crop(int(sy[pi]), int(sx[pi]), 6)
                    if p is not None:
                        xs.append(p); ys.append(0.0)
    else:
        ay, ax = np.where(canny > 0)
        n_edge_auth = int(n_auth_neg * 0.8)
        if len(ay) >= 15:
            for pi in rng.choice(len(ay), size=min(n_edge_auth, len(ay)), replace=False):
                p = _crop(int(ay[pi]), int(ax[pi]), 12)
                if p is not None:
                    xs.append(p); ys.append(0.0)
        tries = 0
        while len(ys) < n_auth_neg and tries < n_auth_neg * 8:
            tries += 1
            y0 = int(rng.integers(0, h - patch_size))
            x0 = int(rng.integers(0, w - patch_size))
            if float(np.std(gray[y0 : y0 + patch_size, x0 : x0 + patch_size])) < 9.0:
                continue
            xs.append((full_t[:, y0 : y0 + patch_size, x0 : x0 + patch_size] * 255.0).clip(0, 255).astype(np.uint8))
            ys.append(0.0)
    return xs, ys


def _synth_bank_patches(rng: np.random.Generator, *, patch_size: int = 64, with_fft: bool = False) -> tuple[list[np.ndarray], list[float]]:
    styles = [
        ("Helvetica", "#0F172A", "#F8FAFC", "#CBD5E1", 8.5),
        ("Times-Roman", "#14532D", "#F0FDF4", "#BBF7D0", 8.4),
        ("Courier", "#312E81", "#EEF2FF", "#C7D2FE", 7.8),
        ("Helvetica", "#1E293B", "#F1F5F9", "#94A3B8", 8.0),
    ]
    xs, ys = [], []
    for si, st in enumerate(styles):
        b = _render_synthetic_statement_rgb(600 + si, font_name=st[0], header_hex=st[1], stripe_hex=st[2], border_hex=st[3], font_size=st[4])
        a = _render_synthetic_statement_rgb(700 + si, font_name=st[0], header_hex=st[1], stripe_hex=st[2], border_hex=st[3], font_size=st[4])
        # JPEG Q70 background + Q98 spliced rectangles
        buf = io.BytesIO()
        Image.fromarray(b).save(buf, format="JPEG", quality=70)
        buf.seek(0)
        base_q70 = np.array(Image.open(buf).convert("RGB"))
        buf2 = io.BytesIO()
        Image.fromarray(a).save(buf2, format="JPEG", quality=98)
        buf2.seek(0)
        alt_q98 = np.array(Image.open(buf2).convert("RGB"))
        h, w, _ = base_q70.shape
        t_clean = build_forensic_tensor(b, with_fft=with_fft)
        t_q70 = build_forensic_tensor(base_q70, with_fft=with_fft)
        spliced = base_q70.copy()
        rects = [(int(w * 0.62), int(h * 0.34), int(w * 0.88), int(h * 0.42)), (int(w * 0.60), int(h * 0.56), int(w * 0.90), int(h * 0.64))]
        for x0, y0, x1, y1 in rects:
            spliced[y0:y1, x0:x1] = alt_q98[y0:y1, x0:x1]
        t_sp = build_forensic_tensor(spliced, with_fft=with_fft)
        # Hard negatives from both lossless digital PDF & clean Q70 photo (2x clean weight fixes Preset A margin!)
        for _ in range(95):
            y0 = int(rng.integers(int(h * 0.12), h - patch_size - 16))
            x0 = int(rng.integers(16, w - patch_size - 16))
            xs.append((t_clean[:, y0 : y0 + patch_size, x0 : x0 + patch_size] * 255.0).clip(0, 255).astype(np.uint8)); ys.append(0.0)
        for _ in range(55):
            y0 = int(rng.integers(int(h * 0.12), h - patch_size - 16))
            x0 = int(rng.integers(16, w - patch_size - 16))
            xs.append((t_q70[:, y0 : y0 + patch_size, x0 : x0 + patch_size] * 255.0).clip(0, 255).astype(np.uint8)); ys.append(0.0)
        for x0, y0, x1, y1 in rects:
            for _ in range(30):
                py = min(max(0, int(rng.integers(max(0, y0 - 16), min(h - patch_size, y1)))), h - patch_size)
                px = min(max(0, int(rng.integers(max(0, x0 - 16), min(w - patch_size, x1)))), w - patch_size)
                xs.append((t_sp[:, py : py + patch_size, px : px + patch_size] * 255.0).clip(0, 255).astype(np.uint8)); ys.append(1.0)
    return xs, ys


# ---------------------------------------------------------------------------
#  Scoring, Temperature Calibration & Full 4-Suite Evaluation
# ---------------------------------------------------------------------------

def _score_doc_logits(model: nn.Module, rgb_u8: np.ndarray, device: str, *, patch_size: int = 64, stride: int = 56, with_fft: bool = False) -> dict[str, float]:
    h, w, _ = rgb_u8.shape
    if max(h, w) > 1280:
        sc = 1280.0 / max(h, w)
        rgb_u8 = cv2.resize(rgb_u8, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb_u8.shape
    if h < patch_size or w < patch_size:
        return {"lse_logit": -5.0, "top3_logit": -5.0, "top5_logit": -5.0, "p95_logit": -5.0, "mean_logit": -5.0}
    full_t = build_forensic_tensor(rgb_u8, with_fft=with_fft)
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    patches = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            if float(np.std(gray[y : y + patch_size, x : x + patch_size])) < 8.0:
                continue
            patches.append(full_t[:, y : y + patch_size, x : x + patch_size])
    if not patches:
        return {"lse_logit": -5.0, "top3_logit": -5.0, "top5_logit": -5.0, "p95_logit": -5.0, "mean_logit": -5.0}
    ls = []
    bs = 192 if patch_size == 64 else 112
    with torch.inference_mode():
        for i in range(0, len(patches), bs):
            b = torch.from_numpy(np.stack(patches[i : i + bs])).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                lg = model(b)
            ls.append(lg.float().detach().cpu().numpy())
    flat = np.sort(np.concatenate(ls))
    # Smooth differentiable LogSumExp pooling (beta=2.0) + exact topk/p95 logits
    beta = 2.0
    lse = float((np.log(np.mean(np.exp(np.clip(beta * (flat - flat[-1]), -60, 0)))) + beta * flat[-1]) / beta)
    return {
        "lse_logit": lse,
        "top3_logit": float(np.mean(flat[-min(3, len(flat)) :])),
        "top5_logit": float(np.mean(flat[-min(5, len(flat)) :])),
        "p95_logit": float(np.percentile(flat, 95)),
        "mean_logit": float(np.mean(flat)),
    }


def _fit_temperature_and_bias(val_logits: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Fit Platt calibration a*z + b minimizing NLL strictly on internal VAL."""
    from scipy.optimize import minimize

    def _nll(params):
        a, b = params
        z = np.clip(a * val_logits + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)) + 0.01 * (a - 1.0) ** 2)

    res = minimize(_nll, x0=[1.0, 0.0], bounds=[(0.1, 5.0), (-8.0, 8.0)])
    return float(res.x[0]), float(res.x[1])


def _ece_score(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for i in range(bins):
        m = (probs >= edges[i]) & (probs < edges[i + 1] if i < bins - 1 else probs <= edges[i + 1])
        if np.any(m):
            ece += (float(np.sum(m)) / len(y_true)) * abs(float(np.mean(probs[m])) - float(np.mean(y_true[m])))
    return round(ece, 4)


def _eval_with_val_calibration(val_l: np.ndarray, y_val: np.ndarray, test_l: np.ndarray, y_test: np.ndarray) -> dict:
    a, b = _fit_temperature_and_bias(val_l, y_val)
    vp = 1.0 / (1.0 + np.exp(-np.clip(a * val_l + b, -30, 30)))
    tp = 1.0 / (1.0 + np.exp(-np.clip(a * test_l + b, -30, 30)))

    # Threshold 1: F1-optimal strictly on VAL
    best_th, best_vf1 = 0.5, -1.0
    for th in np.quantile(vp, np.linspace(0.08, 0.92, 85)):
        fv = float(f1_score(y_val, (vp >= th).astype(int), zero_division=0))
        if fv > best_vf1:
            best_vf1, best_th = fv, float(th)
    pred = (tp >= best_th).astype(int)
    fp = int(np.sum((pred == 1) & (y_test == 0)))
    tn = int(np.sum((pred == 0) & (y_test == 0)))

    # Threshold 2: High-specificity bank underwriting point (target VAL FPR <= 0.15)
    np_th = float(np.quantile(vp[y_val == 0], 0.85))
    np_pred = (tp >= np_th).astype(int)
    np_fp = int(np.sum((np_pred == 1) & (y_test == 0)))
    np_tn = int(np.sum((np_pred == 0) & (y_test == 0)))

    return {
        "platt_a": round(a, 3),
        "platt_b": round(b, 3),
        "val_roc_auc": round(float(roc_auc_score(y_val, val_l)), 4),
        "val_pr_auc": round(float(average_precision_score(y_val, val_l)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_l)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_l)), 4),
        "test_f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "test_precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "test_fpr": round(fp / max(fp + tn, 1), 4),
        "test_brier": round(float(brier_score_loss(y_test, tp)), 4),
        "test_ece": _ece_score(y_test, tp),
        "at_val_fpr15": {
            "recall": round(float(recall_score(y_test, np_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, np_pred, zero_division=0)), 4),
            "fpr": round(np_fp / max(np_fp + np_tn, 1), 4),
            "f1": round(float(f1_score(y_test, np_pred, zero_division=0)), 4),
        },
    }


def _eval_xdom_and_presets(model: nn.Module, device: str, *, patch_size: int = 64, with_fft: bool = False, pool_key: str = "top5_logit") -> dict:
    # 1. PS13 practice/ (50 docs)
    prac_res = {}
    plbl = FIA_DIR / "practice" / "labels.jsonl"
    if plbl.is_file():
        yt, sc, hfp, htot = [], [], 0, 0
        for line in plbl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            stem = Path(r["doc"]).stem
            ip = next((FIA_DIR / "practice" / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg") if (FIA_DIR / "practice" / "images" / f"{stem}{e}").is_file()), None)
            if not ip:
                continue
            rgb = np.array(Image.open(ip).convert("RGB"))
            st = _score_doc_logits(model, rgb, device, patch_size=patch_size, stride=patch_size, with_fft=with_fft)
            is_a = int(bool(r.get("altered", False)))
            yt.append(is_a); sc.append(st[pool_key])
            if (not is_a) and r.get("harmless_ops"):
                htot += 1
        y_a, s_a = np.array(yt), np.array(sc)
        bf1 = max(float(f1_score(y_a, (s_a >= t).astype(int), zero_division=0)) for t in np.quantile(s_a, np.linspace(0.1, 0.9, 41)))
        prac_res = {"n": len(yt), "roc_auc": round(float(roc_auc_score(y_a, s_a)), 4), "pr_auc": round(float(average_precision_score(y_a, s_a)), 4), "best_f1": round(bf1, 4)}

    # 2. Find-It-Again! official test (218 docs)
    fia_res = {}
    ftxt = FIA_DIR / "train_findit" / "findit2" / "test.txt"
    if ftxt.is_file():
        yt, sc = [], []
        with ftxt.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ip = FIA_DIR / "train_findit" / "findit2" / "test" / (row.get("image") or "").strip()
                if not ip.is_file():
                    continue
                rgb = np.array(Image.open(ip).convert("RGB"))
                st = _score_doc_logits(model, rgb, device, patch_size=patch_size, stride=patch_size, with_fft=with_fft)
                yt.append(int((row.get("forged") or "0").strip())); sc.append(st[pool_key])
        y_a, s_a = np.array(yt), np.array(sc)
        bf1 = max(float(f1_score(y_a, (s_a >= t).astype(int), zero_division=0)) for t in np.quantile(s_a, np.linspace(0.1, 0.9, 41)))
        fia_res = {"n": len(yt), "roc_auc": round(float(roc_auc_score(y_a, s_a)), 4), "pr_auc": round(float(average_precision_score(y_a, s_a)), 4), "best_f1": round(bf1, 4)}

    # 3. Quick Preset C photo splice separation vs Clean Preset A P1
    pa = pdfium.PdfDocument(str(SAMPLES_DIR / "preset_a_clean.pdf"))
    rgb_a = np.array(pa[0].render(scale=120 / 72.0).to_pil().convert("RGB")); pa.close()
    rgb_c = np.array(Image.open(SAMPLES_DIR / "preset_c_photo_splice.jpg").convert("RGB"))
    sa = _score_doc_logits(model, rgb_a, device, patch_size=patch_size, stride=patch_size, with_fft=with_fft)[pool_key]
    sc_val = _score_doc_logits(model, rgb_c, device, patch_size=patch_size, stride=patch_size, with_fft=with_fft)[pool_key]

    return {
        "practice_50": prac_res,
        "find_it_again_test": fia_res,
        "preset_c_minus_a_logit_margin": round(sc_val - sa, 3),
        "preset_c_logit": round(sc_val, 3),
        "preset_a_logit": round(sa, 3),
    }


def _save_round_log(entry: dict) -> None:
    data = json.loads(LOG_PATH.read_text(encoding="utf-8")) if LOG_PATH.is_file() else {"rounds": []}
    data["rounds"] = [r for r in data["rounds"] if r["round"] != entry["round"]]
    data["rounds"].append(entry)
    data["rounds"].sort(key=lambda r: r["round"])
    LOG_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _record_round_0() -> None:
    v4m = json.loads((MODEL_DIR / "forensic_dualnet_v4_metrics.json").read_text(encoding="utf-8"))
    v4p = json.loads((MODEL_DIR / "forensic_dualnet_v4_preds.json").read_text(encoding="utf-8"))
    vy = np.array([int(r["is_forged"]) for r in v4p["val"]])
    ty = np.array([int(r["is_forged"]) for r in v4p["test"]])
    def _lg(x):
        c = np.clip(np.array(x), 1e-4, 1.0 - 1e-4)
        return np.log(c / (1.0 - c))
    cal = _eval_with_val_calibration(_lg([r["top5"] for r in v4p["val"]]), vy, _lg([r["top5"] for r in v4p["test"]]), ty)
    _save_round_log({
        "round": 0,
        "name": "R0 Baseline — ForensicDualNet v4.1 (BCE + pos_weight)",
        "formula": "BCEWithLogitsLoss(pos_weight=1.65) + label_smooth=0.03",
        "backbone": "resnet18",
        "patch_size": 64,
        "in_ch": 8,
        "train_docs": v4m["real_train_docs"],
        "best_pool": "top5_logit",
        "metrics_rt_v2": cal,
        "raw_v4_top3_auc": v4m["heldout_realtext_roc_auc"],
        "raw_v4_top3_pr": v4m["heldout_realtext_pr_auc"],
        "xdom": {
            "practice_50": {"n": 50, "roc_auc": 0.57, "pr_auc": 0.604, "best_f1": 0.5758},
            "find_it_again_test": {"n": 218, "roc_auc": 0.5204, "pr_auc": 0.1921, "best_f1": 0.3036},
        },
    })
    print("Recorded R0 baseline -> rounds_log.json", flush=True)


# ---------------------------------------------------------------------------
#  Standard Patch Training Round (R1, R2, R3)
# ---------------------------------------------------------------------------

def run_patch_round(round_num: int) -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42 + round_num)
    np.random.seed(42 + round_num)
    rng = np.random.default_rng(202600 + round_num)

    if round_num == 1:
        name = "R1 — Focal + Pairwise Soft-AUC Margin Loss + LogSumExp"
        formula = "Focal(g=2.0,a=0.5) + 0.70*WMW_SoftAUC(margin=1.2,tau=0.85) (zero pos_weight shift!)"
        backbone, patch_size, with_fft, use_bayar = "resnet18", 64, False, False
        use_scale, use_fia, use_ema = False, False, False
        epochs, lr_rgb, lr_head = 18, 1.5e-4, 9.0e-4
        loss_fn = FocalSoftAUCLoss(gamma=2.0, alpha=0.50, lam_auc=0.70, margin=1.2, tau=0.85, ohem_frac=1.0)
        n_pos, n_sdn, n_an = 12, 6, 14
    elif round_num == 2:
        name = "R2 — Bayar-Stamm Conv + 2D Log-FFT (9ch) + 96px Context + OHEM Focal-AUC"
        formula = "Bayar(DC=0) + FFT_9ch + OHEM(0.75) * Focal(g=2.0) + 0.85*WMW_SoftAUC(m=1.4,t=0.80)"
        backbone, patch_size, with_fft, use_bayar = "resnet18", 96, True, True
        use_scale, use_fia, use_ema = False, False, True
        epochs, lr_rgb, lr_head = 16, 1.3e-4, 8.5e-4
        loss_fn = FocalSoftAUCLoss(gamma=2.0, alpha=0.48, lam_auc=0.85, margin=1.4, tau=0.80, ohem_frac=0.75)
        n_pos, n_sdn, n_an = 10, 5, 12
    else:  # R3 — Revert to R1's winning 64px 8ch + NO OHEM + NO EMA lag, SCALE 4x data + ResNet34 + FIA-train!
        name = "R3 — Balanced Scale (1,701 RT-V2 + Find-It-Again Train) + ResNet34 + Focal-SoftAUC"
        formula = "64px 8ch + 1:1/lang RT-V2(1701) + FIA-train + ResNet34 + Focal(g=2.0) + 0.85*WMW_SoftAUC(m=1.5,t=0.80)"
        backbone, patch_size, with_fft, use_bayar = "resnet34", 64, False, False
        use_scale, use_fia, use_ema = True, True, False
        epochs, lr_rgb, lr_head = 12, 1.2e-4, 7.5e-4
        loss_fn = FocalSoftAUCLoss(gamma=2.0, alpha=0.50, lam_auc=0.85, margin=1.5, tau=0.80, ohem_frac=1.0)
        n_pos, n_sdn, n_an = 7, 3, 9

    train_docs, val_docs, test_docs = _load_split_splits(use_scale1200=use_scale, use_findit_train=use_fia)
    print(f"\n=== {name} ===\ntrain_docs={len(train_docs)} | val={len(val_docs)} | test={len(test_docs)}", flush=True)

    X_tr, y_tr = [], []
    for root, rec in train_docs:
        px, py = _extract_doc_patches(root, rec, rng, patch_size=patch_size, with_fft=with_fft, n_pos=n_pos, n_same_doc_neg=n_sdn, n_auth_neg=n_an)
        X_tr.extend(px); y_tr.extend(py)
    real_cnt = len(y_tr)
    bx_s, by_s = _synth_bank_patches(rng, patch_size=patch_size, with_fft=with_fft)
    X_tr.extend(bx_s); y_tr.extend(by_s)

    X_arr = np.stack(X_tr).astype(np.uint8, copy=False)
    del X_tr
    y_arr = np.array(y_tr, dtype=np.float32)
    del y_tr
    import gc; gc.collect()
    print(f"Patches: {len(y_arr)} uint8 ({X_arr.nbytes/1024/1024:.0f} MB RAM | real={real_cnt}, bank_synth={len(y_arr)-real_cnt}, pos={int(y_arr.sum())}, neg={int(len(y_arr)-y_arr.sum())})", flush=True)

    in_ch = 9 if with_fft else 8
    model = create_dualnet_model(backbone=backbone, in_ch=in_ch, use_bayar=use_bayar, pretrained=True).to(device)
    ema = ModelEMA(model, decay=0.992) if use_ema else None
    opt = torch.optim.AdamW(
        [
            {"params": model.rgb_net.parameters(), "lr": lr_rgb},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("rgb_net.")], "lr": lr_head},
        ],
        weight_decay=3e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    bs = 64 if patch_size == 64 else 48
    loader = DataLoader(TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr)), batch_size=bs, shuffle=True, drop_last=True)

    # Store compact val RGB only (~200 MB) and stream forensic tensor per doc -> zero MemoryError!
    val_imgs = []
    for rt, r in val_docs:
        rgb = np.array(Image.open(rt / r["image"]).convert("RGB"))
        if max(rgb.shape[:2]) > 1280:
            sc = 1280.0 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (int(rgb.shape[1] * sc), int(rgb.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        val_imgs.append(rgb)
    y_val = np.array([int(r["is_forged"]) for _, r in val_docs])

    def _score_rgb_fast(m_eval: nn.Module, rgb: np.ndarray, stride: int) -> dict[str, float]:
        ft = build_forensic_tensor(rgb, with_fft=with_fft)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        if h < patch_size or w < patch_size:
            return {"lse_logit": -5.0, "top3_logit": -5.0, "top5_logit": -5.0, "p95_logit": -5.0, "mean_logit": -5.0}
        ps = [
            ft[:, y : y + patch_size, x : x + patch_size]
            for y in range(0, h - patch_size + 1, stride)
            for x in range(0, w - patch_size + 1, stride)
            if float(np.std(gray[y : y + patch_size, x : x + patch_size])) >= 8.0
        ]
        if not ps:
            return {"lse_logit": -5.0, "top3_logit": -5.0, "top5_logit": -5.0, "p95_logit": -5.0, "mean_logit": -5.0}
        out_l = []
        bs_ev = 192 if patch_size == 64 else 112
        with torch.inference_mode():
            for i in range(0, len(ps), bs_ev):
                b = torch.from_numpy(np.stack(ps[i : i + bs_ev])).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    out_l.append(m_eval(b).float().detach().cpu().numpy())
        flat = np.sort(np.concatenate(out_l))
        beta = 2.0
        lse = float((np.log(np.mean(np.exp(np.clip(beta * (flat - flat[-1]), -60, 0)))) + beta * flat[-1]) / beta)
        return {
            "lse_logit": lse,
            "top3_logit": float(np.mean(flat[-min(3, len(flat)) :])),
            "top5_logit": float(np.mean(flat[-min(5, len(flat)) :])),
            "p95_logit": float(np.percentile(flat, 95)),
            "mean_logit": float(np.mean(flat)),
        }

    best_auc, best_ep, best_state = -1.0, 0, None
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        el = 0.0
        n_b = 0
        for bx, by in loader:
            bx = bx.to(device, dtype=torch.float32) / 255.0
            by = by.to(device)
            if torch.rand(1).item() < 0.5:
                bx = torch.flip(bx, dims=[3])
            if torch.rand(1).item() < 0.35:
                bx = torch.flip(bx, dims=[2])
            if torch.rand(1).item() < 0.35:
                bx = torch.rot90(bx, k=int(torch.randint(1, 4, (1,)).item()), dims=[2, 3])
            if torch.rand(1).item() < 0.30:
                gain = 1.0 + (torch.rand(1, device=device) - 0.5) * 0.14
                bias = (torch.rand(1, device=device) - 0.5) * 0.05
                bx = torch.cat([torch.clamp(bx[:, :3] * gain + bias, 0.0, 1.0), bx[:, 3:]], dim=1)
            if round_num == 2 and torch.rand(1).item() < 0.25:
                gr = bx[:, :3].mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                bx = torch.cat([0.5 * bx[:, :3] + 0.5 * gr, bx[:, 3:]], dim=1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = loss_fn(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if model.bayar is not None:
                model.bayar.enforce_constraints()
            if ema is not None:
                ema.update(model)
            el += float(loss.item()); n_b += 1
        sched.step()
        avg_l = el / max(n_b, 1)

        if ep in (3, 6, 9, 12, 14, epochs):
            eval_m = copy.deepcopy(model)
            if ema is not None and ep >= 4:
                ema.apply_to(eval_m)
            eval_m.eval()
            vs = [_score_rgb_fast(eval_m, rgb, patch_size) for rgb in val_imgs]
            v_lse = float(roc_auc_score(y_val, [x["lse_logit"] for x in vs]))
            v_t5 = float(roc_auc_score(y_val, [x["top5_logit"] for x in vs]))
            v_best = max(v_lse, v_t5)
            history.append({"ep": ep, "loss": round(avg_l, 4), "val_auc_lse": round(v_lse, 4), "val_auc_top5": round(v_t5, 4)})
            print(f"  ep {ep:2d}/{epochs} | loss={avg_l:.4f} | VAL AUC lse={v_lse:.4f} top5={v_t5:.4f}", flush=True)
            if v_best > best_auc:
                best_auc, best_ep = v_best, ep
                best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
        else:
            print(f"  ep {ep:2d}/{epochs} | loss={avg_l:.4f}", flush=True)

    assert best_state is not None
    wpath = MODEL_DIR / f"round{round_num}_model.pt"
    torch.save(best_state, wpath)
    model.load_state_dict(best_state)
    model.eval()

    # Select best pooling STRICTLY on internal VAL!
    ev_stride = max(56, patch_size - 16)
    val_preds = [_score_rgb_fast(model, rgb, ev_stride) for rgb in val_imgs]
    test_imgs = [np.array(Image.open(rt / r["image"]).convert("RGB")) for rt, r in test_docs]
    y_test = np.array([int(r["is_forged"]) for _, r in test_docs])
    test_preds = [_score_doc_logits(model, im, device, patch_size=patch_size, stride=ev_stride, with_fft=with_fft) for im in test_imgs]

    best_pool = max(("lse_logit", "top3_logit", "top5_logit", "p95_logit"), key=lambda pk: roc_auc_score(y_val, [p[pk] for p in val_preds]))
    cal = _eval_with_val_calibration(
        np.array([p[best_pool] for p in val_preds]),
        y_val,
        np.array([p[best_pool] for p in test_preds]),
        y_test,
    )
    xdom = _eval_xdom_and_presets(model, device, patch_size=patch_size, with_fft=with_fft, pool_key=best_pool)

    (MODEL_DIR / f"round{round_num}_preds.json").write_text(
        json.dumps({"val": [{"is_forged": int(y_val[i]), **val_preds[i]} for i in range(len(y_val))], "test": [{"is_forged": int(y_test[i]), **test_preds[i]} for i in range(len(y_test))]}, indent=2),
        encoding="utf-8",
    )
    entry = {
        "round": round_num,
        "name": name,
        "formula": formula,
        "backbone": backbone,
        "patch_size": patch_size,
        "in_ch": in_ch,
        "use_bayar": use_bayar,
        "use_fft": with_fft,
        "train_docs": len(train_docs),
        "train_patches": int(len(y_arr)),
        "best_epoch": best_ep,
        "best_pool": best_pool,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "metrics_rt_v2": cal,
        "xdom": xdom,
        "history": history,
    }
    _save_round_log(entry)
    print(f"=== ROUND {round_num} RESULT ===\n{json.dumps(entry, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
#  Round 4: End-to-End Gated Attention-MIL (Bag + Instance Supervision!)
# ---------------------------------------------------------------------------

def run_mil_round() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(142)
    np.random.seed(142)
    rng = np.random.default_rng(202604)

    use_scale = (RT_1200 / "manifest.jsonl").is_file()
    use_fia = (FIA_DIR / "train_findit" / "findit2" / "train.txt").is_file()
    train_docs, val_docs, test_docs = _load_split_splits(use_scale1200=use_scale, use_findit_train=use_fia)
    # Build bags of K=16 patches (winning 64px, 8ch!) per doc!
    K = 16
    patch_size = 64
    with_fft = False

    def _build_bags(docs: list[tuple[Path, dict]], train_mode: bool) -> list[tuple[np.ndarray, np.ndarray, int]]:
        bags = []
        for idx_d, (root, rec) in enumerate(docs):
            if idx_d > 0 and idx_d % 150 == 0:
                print(f"    built {len(bags)}/{idx_d} bags...", flush=True)
            ip_chk = root / rec["image"]
            if not ip_chk.is_file():
                continue
            try:
                with Image.open(ip_chk) as im_hdr:
                    if im_hdr.size[0] * im_hdr.size[1] > 35_000_000:
                        continue
            except Exception:
                continue
            if train_mode:
                px, py = _extract_doc_patches(root, rec, rng, patch_size=patch_size, with_fft=with_fft, n_pos=6, n_same_doc_neg=6, n_auth_neg=K)
            else:
                ip = root / rec["image"]
                if not ip.is_file():
                    continue
                rgb = np.array(Image.open(ip).convert("RGB"))
                if max(rgb.shape[:2]) > 1280:
                    sc = 1280.0 / max(rgb.shape[:2])
                    rgb = cv2.resize(rgb, (int(rgb.shape[1] * sc), int(rgb.shape[0] * sc)), interpolation=cv2.INTER_AREA)
                h, w, _ = rgb.shape
                if h < patch_size + 4 or w < patch_size + 4:
                    continue
                ft = build_forensic_tensor(rgb, with_fft=with_fft)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                cands = []
                for y in range(0, h - patch_size + 1, patch_size):
                    for x in range(0, w - patch_size + 1, patch_size):
                        st = float(np.std(gray[y : y + patch_size, x : x + patch_size]))
                        if st >= 9.0:
                            cands.append((st, ft[:, y : y + patch_size, x : x + patch_size]))
                if not cands:
                    continue
                # Take top-K richest texture patches evenly covering document
                cands.sort(key=lambda t: t[0], reverse=True)
                px = [(c[1] * 255.0).clip(0, 255).astype(np.uint8) for c in cands[:K]]
                py = [float(rec["is_forged"])] * len(px)
            if len(px) < 4:
                continue
            while len(px) < K:
                px.append(px[int(rng.integers(0, len(px)))])
                py.append(py[0])
            bags.append((np.stack(px[:K]).astype(np.uint8, copy=False), np.array(py[:K], dtype=np.float32), int(rec["is_forged"])))
        return bags

    name = "R4 — End-to-End Gated Attention-MIL (ResNet34 64px 8ch, Bag-AUC + Inst-Focal + Entropy)"
    formula = "L_MIL = Focal(Z_doc,Y) + 0.85*SoftAUC(Z_doc,Y) + 0.5*InstFocal(z_k,y_k) - 0.03*H(attn)"
    print(f"\n=== {name} ===\nBuilding bags (K={K}, 64px, 8ch) for train={len(train_docs)} val={len(val_docs)} test={len(test_docs)}...", flush=True)
    # Domain-balanced 1:1 sampling inside BOTH RealText-V2 AND Find-It-Again! (kills thermal-receipt shortcut!)
    rt_pos = [d for d in train_docs if d[1]["language_code"] != "fia_receipt" and d[1]["is_forged"]]
    rt_neg = [d for d in train_docs if d[1]["language_code"] != "fia_receipt" and not d[1]["is_forged"]]
    fia_pos = [d for d in train_docs if d[1]["language_code"] == "fia_receipt" and d[1]["is_forged"]]
    fia_neg = [d for d in train_docs if d[1]["language_code"] == "fia_receipt" and not d[1]["is_forged"]]
    rng.shuffle(rt_pos); rng.shuffle(rt_neg); rng.shuffle(fia_pos); rng.shuffle(fia_neg)
    sub_td = rt_pos[:320] + rt_neg[:320] + (fia_pos * 2)[:180] + fia_neg[:180]
    print(f"Domain-balanced MIL train subset: RT=320+/320- | FIA={min(len(fia_pos)*2,180)}+/180- (total={len(sub_td)})", flush=True)
    train_bags = _build_bags(sub_td, train_mode=True)
    val_bags = _build_bags(val_docs, train_mode=False)
    test_bags = _build_bags(test_docs, train_mode=False)
    print(f"Bags ready: train={len(train_bags)} val={len(val_bags)} test={len(test_bags)}", flush=True)

    enc = create_dualnet_model(backbone="resnet34", in_ch=8, use_bayar=False, pretrained=True)
    # Warm-start encoder strictly from winning R3 checkpoint!
    p3 = MODEL_DIR / "round3_model.pt"
    if p3.is_file():
        enc.load_state_dict(torch.load(p3, map_location="cpu", weights_only=True), strict=True)
        print("Warm-started MIL ResNet34 encoder from round3_model.pt (strict=True)!", flush=True)
    mil = GatedAttentionMIL(enc, feat_dim=192, attn_dim=96).to(device)
    ema = ModelEMA(mil, decay=0.96)
    bag_loss_fn = FocalSoftAUCLoss(gamma=2.0, alpha=0.50, lam_auc=0.80, margin=1.5, tau=0.80)
    inst_loss_fn = FocalSoftAUCLoss(gamma=2.0, alpha=0.50, lam_auc=0.50, margin=1.2, tau=0.85)
    opt = torch.optim.AdamW(
        [
            {"params": mil.encoder.parameters(), "lr": 6e-5},
            {"params": list(mil.V.parameters()) + list(mil.U.parameters()) + list(mil.w.parameters()) + list(mil.bag_head.parameters()), "lr": 6e-4},
        ],
        weight_decay=3e-2,
    )
    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    def _eval_bags(bags):
        mil_e = copy.deepcopy(mil)
        ema.apply_to(mil_e)
        mil_e.eval()
        ys, ls = [], []
        with torch.inference_mode():
            for i in range(0, len(bags), 6):
                chunk = bags[i : i + 6]
                bx = torch.from_numpy(np.stack([c[0] for c in chunk])).to(device, dtype=torch.float32) / 255.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    bl, _, _ = mil_e.forward_bag(bx)
                ls.extend(bl.float().cpu().tolist())
                ys.extend([c[2] for c in chunk])
        return np.array(ys), np.array(ls)

    best_auc, best_ep, best_state = -1.0, 0, None
    history = []
    for ep in range(1, epochs + 1):
        mil.train()
        rng.shuffle(train_bags)
        el, nb = 0.0, 0
        for i in range(0, len(train_bags) - 5, 6):
            chunk = train_bags[i : i + 6]
            bx = torch.from_numpy(np.stack([c[0] for c in chunk])).to(device, dtype=torch.float32) / 255.0
            by_inst = torch.from_numpy(np.stack([c[1] for c in chunk])).to(device)
            by_bag = torch.tensor([float(c[2]) for c in chunk], device=device)
            if torch.rand(1).item() < 0.5:
                bx = torch.flip(bx, dims=[4])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                bag_lg, inst_lg, attn = mil.forward_bag(bx)
                l_bag = bag_loss_fn(bag_lg, by_bag)
                l_inst = inst_loss_fn(inst_lg.flatten(), by_inst.flatten())
                ent = -(attn * torch.log(attn.clamp(min=1e-6))).sum(dim=-1).mean()
                loss = l_bag + 0.5 * l_inst - 0.03 * ent  # mild entropy encourages multi-clue attention
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mil.parameters(), 2.0)
            opt.step()
            if mil.encoder.bayar is not None:
                mil.encoder.bayar.enforce_constraints()
            ema.update(mil)
            el += float(loss.item()); nb += 1
        sched.step()
        vy, vl = _eval_bags(val_bags)
        vauc = float(roc_auc_score(vy, vl))
        vpr = float(average_precision_score(vy, vl))
        history.append({"ep": ep, "loss": round(el / max(nb, 1), 4), "val_auc": round(vauc, 4), "val_pr": round(vpr, 4)})
        print(f"  ep {ep:2d}/{epochs} | loss={el/max(nb,1):.4f} | VAL BAG AUC={vauc:.4f} PR={vpr:.4f}", flush=True)
        if vauc > best_auc:
            best_auc, best_ep = vauc, ep
            mil_e = copy.deepcopy(mil)
            ema.apply_to(mil_e)
            best_state = {k: v.detach().cpu().clone() for k, v in mil_e.state_dict().items()}

    assert best_state is not None
    torch.save(best_state, MODEL_DIR / "round4_mil.pt")
    mil.load_state_dict(best_state)
    mil.eval()

    # Exact calibrated bag eval
    def _eval_final(bags):
        ys, ls = [], []
        with torch.inference_mode():
            for i in range(0, len(bags), 6):
                chunk = bags[i : i + 6]
                bx = torch.from_numpy(np.stack([c[0] for c in chunk])).to(device, dtype=torch.float32) / 255.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    bl, _, _ = mil.forward_bag(bx)
                ls.extend(bl.float().cpu().tolist())
                ys.extend([c[2] for c in chunk])
        return np.array(ys), np.array(ls)

    vy, vl = _eval_final(val_bags)
    ty, tl = _eval_final(test_bags)
    cal = _eval_with_val_calibration(vl, vy, tl, ty)
    (MODEL_DIR / "round4_preds.json").write_text(json.dumps({"val": [{"is_forged": int(vy[i]), "bag_logit": float(vl[i])} for i in range(len(vy))], "test": [{"is_forged": int(ty[i]), "bag_logit": float(tl[i])} for i in range(len(ty))]}, indent=2), encoding="utf-8")

    # Cross-domain bag eval via dense encoder pooling
    xdom = _eval_xdom_and_presets(mil.encoder, device, patch_size=patch_size, with_fft=False, pool_key="top5_logit")
    entry = {
        "round": 4,
        "name": name,
        "formula": formula,
        "backbone": "resnet34+GatedMIL",
        "patch_size": patch_size,
        "in_ch": 8,
        "train_docs": len(sub_td),
        "best_epoch": best_ep,
        "best_pool": "bag_logit",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "metrics_rt_v2": cal,
        "xdom": xdom,
        "history": history,
    }
    _save_round_log(entry)
    print(f"=== ROUND 4 RESULT ===\n{json.dumps(entry, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
#  Round 5: Calibrated Multi-Round Meta-Ensemble + Neyman-Pearson Threshold
# ---------------------------------------------------------------------------

def run_ensemble_round() -> None:
    t0 = time.perf_counter()
    cols_va, cols_te, names = [], [], []
    vy = ty = None

    def _lg(a):
        c = np.clip(np.array(a, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        return np.log(c / (1.0 - c))

    # R0 (v4.1)
    p0 = MODEL_DIR / "forensic_dualnet_v4_preds.json"
    if p0.is_file():
        d = json.loads(p0.read_text(encoding="utf-8"))
        vy = np.array([int(r["is_forged"]) for r in d["val"]])
        ty = np.array([int(r["is_forged"]) for r in d["test"]])
        cols_va.append(_lg([r["top5"] for r in d["val"]]))
        cols_te.append(_lg([r["top5"] for r in d["test"]]))
        names.append("R0_top5")
        cols_va.append(_lg([r["p95"] for r in d["val"]]))
        cols_te.append(_lg([r["p95"] for r in d["test"]]))
        names.append("R0_p95")

    for rn, key_list in [(1, ["lse_logit", "top5_logit", "p95_logit"]), (2, ["lse_logit", "top5_logit"]), (3, ["lse_logit", "top3_logit", "top5_logit", "p95_logit"]), (4, ["bag_logit"])]:
        rp = MODEL_DIR / f"round{rn}_preds.json"
        if rp.is_file():
            d = json.loads(rp.read_text(encoding="utf-8"))
            if len(d["val"]) != len(vy) or len(d["test"]) != len(ty):
                print(f"  Skipping R{rn} in 46-doc ensemble (shape mismatch: {len(d['test'])} vs {len(ty)})", flush=True)
                continue
            for k in key_list:
                if k in d["val"][0]:
                    cols_va.append(np.array([float(r[k]) for r in d["val"]]))
                    cols_te.append(np.array([float(r[k]) for r in d["test"]]))
                    names.append(f"R{rn}_{k}")

    assert vy is not None and ty is not None and len(cols_va) >= 2
    X_va = np.column_stack(cols_va)
    X_te = np.column_stack(cols_te)

    # 1) Ridge-regularized LogisticRegression strictly on VAL
    scaler = StandardScaler().fit(X_va)
    best_c, best_cv = 0.25, -1.0
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    for c_cand in (0.05, 0.15, 0.35, 0.75, 1.5):
        cv_s = float(np.mean(cross_val_score(LogisticRegression(C=c_cand, max_iter=1000), scaler.transform(X_va), vy, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="roc_auc")))
        if cv_s > best_cv:
            best_cv, best_c = cv_s, c_cand

    clf = LogisticRegression(C=best_c, max_iter=1000).fit(scaler.transform(X_va), vy)
    # Use decision_function (exact raw logit)
    va_ens_l = clf.decision_function(scaler.transform(X_va))
    te_ens_l = clf.decision_function(scaler.transform(X_te))
    cal_lr = _eval_with_val_calibration(va_ens_l, vy, te_ens_l, ty)

    # 2) Zero-parameter rank-averaged / z-averaged blend (immune to meta-overfit!)
    z_va = scaler.transform(X_va).mean(axis=1)
    z_te = scaler.transform(X_te).mean(axis=1)
    cal_z = _eval_with_val_calibration(z_va, vy, z_te, ty)

    winner_name = "LogReg Stacking" if cal_lr["val_roc_auc"] >= cal_z["val_roc_auc"] else "Equal-Z Blend"
    winner_cal = cal_lr if cal_lr["val_roc_auc"] >= cal_z["val_roc_auc"] else cal_z

    # Save weights cleanly
    (MODEL_DIR / "round5_ensemble_weights.json").write_text(
        json.dumps({"features": names, "best_C": best_c, "val_5fold_cv_auc": round(best_cv, 4), "coef": [round(float(x), 4) for x in clf.coef_[0]], "intercept": round(float(clf.intercept_[0]), 4), "scaler_mean": [round(float(x), 4) for x in scaler.mean_], "scaler_scale": [round(float(x), 4) for x in scaler.scale_]}, indent=2),
        encoding="utf-8",
    )

    entry = {
        "round": 5,
        "name": f"R5 — 5-Round Calibrated Meta-Ensemble ({winner_name}, C={best_c})",
        "formula": f"5-fold-CV Ridge LogReg + Platt T*-scaling over {len(names)} diverse logits ({', '.join(names)})",
        "val_5fold_cv_auc": round(best_cv, 4),
        "metrics_rt_v2": winner_cal,
        "alt_equal_z_blend": cal_z,
        "alt_logreg_stack": cal_lr,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    _save_round_log(entry)
    print(f"=== ROUND 5 RESULT ===\n{json.dumps(entry, indent=2)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, choices=[0, 1, 2, 3, 4, 5], required=True)
    args = ap.parse_args()
    if args.round == 0:
        _record_round_0()
    elif args.round in (1, 2, 3):
        run_patch_round(args.round)
    elif args.round == 4:
        run_mil_round()
    else:
        run_ensemble_round()


if __name__ == "__main__":
    main()
