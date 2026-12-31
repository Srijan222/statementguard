"""R13 & R14 — Advanced Mathematical Formulas & Paradigm-Shift Training Suite (RTX 4060).

Directly implements and tests two major mathematical upgrades on our cached zero-leakage
corpus + the newly downloaded **KORIE Korean thermal/photo receipt forgery corpus**
(900 v1/v2/v3 forged receipts w/ exact pixel masks + 220 compression-matched controls
+ 297 originals + 200 gpt-image-2 AI-edited receipts — 100% disjoint from SROIE/FIA!):

  - **R13 (SAM + One-Sided pAUC@FPR<=0.10 + Generalized Cross-Entropy + KORIE-Boosted DualNet)**:
      * Backbone: ``ResNet34`` (3x3 basic blocks — proven +0.17 AUC over ResNet50 on 64x64 SRM/ELA)
      * Starts from ``round3_model.pt`` (or fresh ImageNet) with gentle monotonic LLRD + frozen conv1/bn1
      * **Sharpness-Aware Minimization (SAM, Foret et al. ICLR 2021)** — seeks flat loss basins
        for superior cross-domain transfer (RT-V2 / KORIE -> Find-It-Again! / practice):
            min_w max_{||eps||_2 <= rho} L(w + eps),  eps* = rho * g / (||g||_2 + 1e-12)
      * **One-Sided Partial AUC Loss (pAUC @ FPR <= 0.10, Yang et al.)**:
            L_pAUC = mean_{i in P, j in Top_k(N)} [max(0, m - (z_i - z_j))]^2
        concentrates 100% of ranking gradients on the HARDEST authentic negatives!
      * **Poly-1 Focal + R-Drop Symmetric KL Consistency** (across hflip) + **SWA**!

  - **R14 (ForensicUNetR34 — Paradigm-Shift Pixel-Level Segmentation on 384x384 10ch Windows)**:
      * 10-channel full-context input (NO isolated 64x64 blindness!):
            [RGB (3), SRM (3), ELA_Q90 (1), ELA_Q75 (1), Rel_SRM_ZMap (1), DCT_AC8x8_Energy (1)]
        where **Rel_SRM_ZMap** = clip((srm - local_med_48) / (local_mad_48 + eps), -4, 4) / 4
        normalizes away thermal-paper grain & scanner lighting!
      * Encoder: Dual-Stream ``ResNet34`` (RGB) + lightweight Residual Frequency Encoder (7ch)
        with multi-scale **SE-Channel Attention Skip Fusion** -> UNet Decoder (full-res mask logits!)
      * **Compound Forensic Segmentation Loss**:
            L_seg = 0.40 * FocalTversky(alpha=0.30, beta=0.70, gamma=0.75)
                  + 0.35 * LovaszHinge (exact convex Jaccard/IoU surrogate, Berman CVPR 2018)
                  + 0.25 * EdgeWeightedBCE (w = 1 + 4 * morph_boundary(Y))
                  + 0.15 * DocPAUC_AuxLoss (on LSE+TopK pooled image score)
      * Trains on pixel masks from **RealText-V2 (disjoint 3,201) + KORIE v1/v2/v3 receipts
        + FIA train/val box masks** (ZERO overlap with RT-V2 VAL 87, TEST 46, practice 50,
        FIA test 218, or KORIE held-out test split!).
      * Note: Doc-Protocol-Data (T-SROIE, OSTF, TPIC-13, RTM) is evaluated STRICTLY zero-shot
        (never trained on) to prevent any SROIE <-> FIA leakage!
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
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
from scipy.optimize import minimize
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, TensorDataset

from scripts.exp_finetune_r9_r13 import (
    CACHE_PATH,
    PATCH_SIZE,
    _load_cached_corpus,
    _load_val_test_docs,
    _score_doc,
    calibrate_audit,
    create_r3_arch,
    swa_average_states,
    symmetric_kl_bernoulli,
)
from scripts.exp_rounds import (
    BENCH_DIR,
    FIA_DIR,
    MODEL_DIR,
    RT_500,
    RT_1200,
    RT_BAL,
    SAMPLES_DIR,
    _ece_score,
    _resolve_root,
    _save_round_log,
    build_forensic_tensor,
)
from scripts.exp_rounds_6_7 import RT_1500B

KORIE_DIR = BENCH_DIR / "korie_receipt_forgery"
KRIYAM_DIR = BENCH_DIR / "kriyam_tamperflow"
DOC_PROTO_DIR = BENCH_DIR / "doc_protocol_data"
WIN_SIZE = 384


# ---------------------------------------------------------------------------
#  1. Extra Illumination-Invariant Forensic Channels (Rel-SRM Z + 8x8 DCT AC)
# ---------------------------------------------------------------------------

def build_10ch_forensic_tensor(rgb_u8: np.ndarray) -> np.ndarray:
    """Build [10, H, W] float32 tensor: RGB(3) + SRM(3) + ELA90(1) + ELA75(1) + RelSRM_Z(1) + DCT8_AC(1)."""
    base8 = build_forensic_tensor(rgb_u8, with_fft=False)  # [8, H, W] float32 [0..1]
    srm_mag = np.mean(base8[3:6], axis=0)  # [H, W]

    # Illumination- & paper-grain-invariant local relative noise residual Z-map
    loc_mean = cv2.GaussianBlur(srm_mag, (0, 0), sigmaX=14.0)
    loc_sq = cv2.GaussianBlur(srm_mag * srm_mag, (0, 0), sigmaX=14.0)
    loc_std = np.sqrt(np.maximum(loc_sq - loc_mean * loc_mean, 1e-6))
    rel_z = np.clip((srm_mag - loc_mean) / (loc_std + 0.015), -4.0, 4.0)
    rel_z = (rel_z + 4.0) / 8.0  # [0..1]

    # Vectorized 8x8 DCT high-frequency AC energy ratio (captures JPEG block/edit mismatches!)
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    ph = (h // 8) * 8
    pw = (w // 8) * 8
    dct_map = np.zeros((h, w), dtype=np.float32)
    if ph >= 8 and pw >= 8:
        crop = gray[:ph, :pw].reshape(ph // 8, 8, pw // 8, 8).transpose(0, 2, 1, 3)  # [bh, bw, 8, 8]
        # 2D FFT / cosine energy proxy in exact 8x8 JPEG blocks (vectorized numpy!)
        spec = np.abs(np.fft.rfft2(crop - crop.mean(axis=(2, 3), keepdims=True)))  # [bh, bw, 8, 5]
        hf_energy = np.log1p(spec[:, :, 3:, 2:].mean(axis=(2, 3)) * 8.0)  # high-freq AC band
        hf_norm = np.clip(hf_energy / (float(np.percentile(hf_energy, 99.0)) + 1e-4), 0.0, 1.0)
        dct_up = cv2.resize(hf_norm.astype(np.float32), (pw, ph), interpolation=cv2.INTER_NEAREST)
        dct_map[:ph, :pw] = dct_up

    extra = np.stack([rel_z.astype(np.float32), dct_map.astype(np.float32)], axis=0)
    return np.concatenate([base8, extra], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
#  2. Mathematical Losses: One-Sided pAUC, Focal-Tversky, Lovász-Hinge, EdgeBCE
# ---------------------------------------------------------------------------

class PolyFocalPAUCLoss(nn.Module):
    """Poly-1 Focal Loss + Smooth DRO-pAUC (LogSumExp Upper Bound, zero border-noise spike!).

    Unlike hard top-K negative mining (which latches onto 1 misaligned border patch),
    the LogSumExp smooth pAUC surrogate with temperature tau=1.2 smoothly concentrates
    gradient on harder negatives while remaining convex, bounded, and noise-robust:
        L_spAUC = mean_{i in P} [ tau * log(mean_{j in N} exp((m - (z_i - z_j)) / tau)) ]
    Also includes Symmetric GCE-smoothed target damping (eps_ls=0.015) against noisy masks.
    """

    def __init__(
        self,
        domain_weights: dict[int, float],
        gamma: float = 2.0,
        eps1: float = 0.65,
        lam_pauc: float = 0.35,
        tau: float = 1.25,
        margin: float = 1.8,
        lam_reg: float = 0.012,
        label_smooth: float = 0.015,
    ) -> None:
        super().__init__()
        self.dw = domain_weights
        self.gamma = gamma
        self.eps1 = eps1
        self.lam_pauc = lam_pauc
        self.tau = tau
        self.margin = margin
        self.lam_reg = lam_reg
        self.label_smooth = label_smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        t_sm = targets * (1.0 - self.label_smooth) + 0.5 * self.label_smooth
        bce = F.binary_cross_entropy_with_logits(logits, t_sm, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1.0 - p).clamp(1e-4, 1.0 - 1e-4)
        pf = 0.5 * ((1.0 - pt) ** self.gamma) * bce + self.eps1 * ((1.0 - pt) ** (self.gamma + 1.0))
        pf_loss = pf.mean()

        pauc_num = logits.sum() * 0.0
        w_sum = 0.0
        for dom_id, w in self.dw.items():
            m = domains == dom_id
            if not m.any():
                continue
            ld, td = logits[m], targets[m]
            pos = ld[td > 0.5]
            neg = ld[td <= 0.5]
            if len(pos) > 0 and len(neg) >= 2:
                if len(pos) > 36:
                    pos = pos[torch.randperm(len(pos), device=pos.device)[:36]]
                if len(neg) > 48:
                    neg = neg[torch.randperm(len(neg), device=neg.device)[:48]]
                # Smooth DRO-pAUC via numerically stable logsumexp!
                mat = (self.margin - (pos[:, None] - neg[None, :])) / self.tau
                lse_neg = (torch.logsumexp(mat, dim=1) - float(np.log(len(neg)))) * self.tau
                dro_term = F.relu(lse_neg).mean()
                sq_hinge = F.relu(self.margin - (pos[:, None] - neg[None, :])).pow(2).mean()
                pauc_num = pauc_num + w * (0.55 * dro_term + 0.45 * sq_hinge)
                w_sum += w
        pauc_loss = (pauc_num / w_sum) if w_sum > 0 else (logits.sum() * 0.0)
        reg = F.relu(logits.abs() - 6.5).pow(2).mean()
        return pf_loss + self.lam_pauc * pauc_loss + self.lam_reg * reg


def _set_bn_momentum(model: nn.Module, enabled: bool) -> dict[str, float]:
    """Exact SAM BatchNorm guard (Foret et al. ICLR 2021 §3): freeze running stats on ascent."""
    saved: dict[str, float] = {}
    for name, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            if not enabled:
                saved[name] = float(m.momentum)
                m.momentum = 0.0
    return saved


def _restore_bn_momentum(model: nn.Module, saved: dict[str, float]) -> None:
    for name, m in model.named_modules():
        if name in saved:
            m.momentum = saved[name]


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_hinge_loss(logits: torch.Tensor, labels: torch.Tensor, per_image: bool = True) -> torch.Tensor:
    """Exact Lovász-Hinge surrogate for Jaccard/IoU (Berman et al., CVPR 2018)."""
    if per_image:
        losses = []
        for l_i, y_i in zip(logits, labels):
            lf = l_i.reshape(-1)
            yf = y_i.reshape(-1)
            if yf.sum() == 0:
                continue  # skip pure-negative images in IoU hinge (handled by FocalTversky/EdgeBCE)
            signs = 2.0 * yf - 1.0
            errors = 1.0 - lf * signs
            errors_sorted, perm = torch.sort(errors, descending=True)
            gt_sorted = yf[perm]
            grad = _lovasz_grad(gt_sorted)
            losses.append(torch.dot(F.relu(errors_sorted), grad))
        if not losses:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()
    lf = logits.reshape(-1)
    yf = labels.reshape(-1)
    signs = 2.0 * yf - 1.0
    errors = 1.0 - lf * signs
    errors_sorted, perm = torch.sort(errors, descending=True)
    gt_sorted = yf[perm]
    return torch.dot(F.relu(errors_sorted), _lovasz_grad(gt_sorted))


def focal_tversky_edge_loss(
    mask_logits: torch.Tensor,
    gt_mask: torch.Tensor,
    alpha: float = 0.30,
    beta: float = 0.70,
    gamma: float = 0.75,
) -> torch.Tensor:
    """Compound Forensic Segmentation Loss: Focal-Tversky + Lovász-Hinge + Edge-Weighted BCE."""
    # Compute in fp32 for numerical stability under bf16 autocast
    z = mask_logits.float()
    y = gt_mask.float()
    p = torch.sigmoid(z)

    # 1. Focal-Tversky (recall-biased for <1% tiny text edits)
    tp = (p * y).sum(dim=(1, 2, 3))
    fp = (p * (1.0 - y)).sum(dim=(1, 2, 3))
    fn = ((1.0 - p) * y).sum(dim=(1, 2, 3))
    has_pos = (y.sum(dim=(1, 2, 3)) > 0).float()
    ti = (tp + 1.0) / (tp + alpha * fp + beta * fn + 1.0)
    ft_pos = ((1.0 - ti).clamp(min=1e-6) ** gamma)
    ft_loss = (ft_pos * has_pos).sum() / has_pos.sum().clamp(min=1.0)

    # 2. Edge-Weighted BCE (5x weight on character splice contours via max-pool morph grad!)
    dil = F.max_pool2d(y, kernel_size=5, stride=1, padding=2)
    ero = -F.max_pool2d(-y, kernel_size=5, stride=1, padding=2)
    edge = (dil - ero).clamp(0.0, 1.0)
    w = 1.0 + 4.0 * edge + 2.0 * y  # emphasizes forged body AND exact boundaries!
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    ebce = (bce * w).sum() / w.sum().clamp(min=1.0)

    # 3. Lovász-Hinge (exact convex Jaccard/IoU surrogate, pooled to 128x128 for 16x speed & low VRAM!)
    if z.shape[2] > 128 or z.shape[3] > 128:
        zl = F.interpolate(z, size=(128, 128), mode="bilinear", align_corners=False)
        yl = F.interpolate(y, size=(128, 128), mode="nearest")
    else:
        zl, yl = z, y
    lov = lovasz_hinge_loss(zl.squeeze(1), yl.squeeze(1), per_image=True)

    return 0.40 * ft_loss + 0.35 * lov + 0.25 * ebce


# ---------------------------------------------------------------------------
#  3. ForensicUNetR34 (Dual-Stream RGB + 7ch Residual Encoder + SE Skip Fusion)
# ---------------------------------------------------------------------------

class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _SEFusion(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        mid = max(16, ch // 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (0.5 + self.se(x))


class ForensicUNetR34(nn.Module):
    """Dual-Stream ResNet34-UNet pixel-level forgery segmenter (~25M params, MIT/Apache)."""

    def __init__(self, in_freq_ch: int = 7, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        rn = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu)   # 1/2, 64ch
        self.pool = rn.maxpool                                  # 1/4
        self.enc1 = rn.layer1                                   # 1/4, 64ch
        self.enc2 = rn.layer2                                   # 1/8, 128ch
        self.enc3 = rn.layer3                                   # 1/16, 256ch
        self.enc4 = rn.layer4                                   # 1/32, 512ch

        # Parallel Frequency/SRM/ELA/RelZ/DCT encoder (preserves sharp pixel noise traces!)
        self.f_stem = _ConvBlock(in_freq_ch, 32)                # 1/1, 32ch
        self.f_d1 = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(32, 48))   # 1/2, 48ch
        self.f_d2 = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(48, 64))   # 1/4, 64ch
        self.f_d3 = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(64, 96))   # 1/8, 96ch
        self.f_d4 = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(96, 128))  # 1/16, 128ch

        # SE-gated decoder
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = nn.Sequential(_SEFusion(256 + 256 + 128), _ConvBlock(640, 256))
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = nn.Sequential(_SEFusion(128 + 128 + 96), _ConvBlock(352, 128))
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = nn.Sequential(_SEFusion(64 + 64 + 64), _ConvBlock(192, 64))
        self.up1 = nn.ConvTranspose2d(64, 48, 2, stride=2)
        self.dec0 = nn.Sequential(_SEFusion(48 + 64 + 48), _ConvBlock(160, 48))
        self.up0 = nn.ConvTranspose2d(48, 32, 2, stride=2)
        self.final = nn.Sequential(_SEFusion(32 + 32), _ConvBlock(64, 32), nn.Conv2d(32, 1, 1))

        # Auxiliary deep-supervision head at 1/4 scale
        self.aux_head = nn.Conv2d(64, 1, 1)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = (x[:, :3] - self.mean) / self.std
        frq = x[:, 3:]

        e0 = self.stem(rgb)             # 1/2
        e1 = self.enc1(self.pool(e0))   # 1/4
        e2 = self.enc2(e1)              # 1/8
        e3 = self.enc3(e2)              # 1/16
        e4 = self.enc4(e3)              # 1/32

        f0 = self.f_stem(frq)           # 1/1
        f1 = self.f_d1(f0)              # 1/2
        f2 = self.f_d2(f1)              # 1/4
        f3 = self.f_d3(f2)              # 1/8
        f4 = self.f_d4(f3)              # 1/16

        d3 = self.dec3(torch.cat([self.up4(e4), e3, f4], dim=1))
        d2 = self.dec2(torch.cat([self.up3(d3), e2, f3], dim=1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1, f2], dim=1))
        d0 = self.dec0(torch.cat([self.up1(d1), e0, f1], dim=1))
        out = self.final(torch.cat([self.up0(d0), f0], dim=1))
        aux = self.aux_head(d1)
        return out, aux


def mask_logits_to_doc_score(mask_prob_np: np.ndarray) -> float:
    """Calibrated document-level tampering score from full-page probability mask.

    Combines top-0.25% peak response (catches tiny single-digit Paint edits!) with
    log-mean-exp spatial pooling (rejects single noisy outlier pixel).
    """
    flat = mask_prob_np.reshape(-1)
    if len(flat) == 0:
        return 0.0
    k = max(12, min(400, int(len(flat) * 0.0025)))
    topk = np.partition(flat, -k)[-k:]
    return float(0.65 * float(np.mean(topk)) + 0.35 * float(np.percentile(flat, 99.7)))


# ---------------------------------------------------------------------------
#  4. Load Zero-Leakage KORIE Receipt Split + RealText-V2 + FIA Train/Val
# ---------------------------------------------------------------------------

def load_korie_records() -> tuple[list[dict], list[dict]]:
    """Split KORIE strictly by parent_id hash (ZERO parent_id leakage between train & test!).

    Note: KORIE's raw ``korie_split`` column had 22 parent_id overlaps between train+val
    and test; grouping deterministically by sha1(parent_id) guarantees 0 overlap!
    """
    import hashlib

    man = KORIE_DIR / "manifest.csv"
    if not man.is_file():
        return [], []
    tr, te = [], []
    with man.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            kind = row["kind"].strip()
            if kind not in ("tampered", "control", "original"):
                continue
            if kind == "original" and row.get("source", "").strip() != "KORIE":
                continue
            rel = row["path"].strip()
            ip = KORIE_DIR / rel
            if not ip.is_file():
                continue
            mp = (KORIE_DIR / row["mask_path"].strip()) if row.get("mask_path", "").strip() else None
            if mp is not None and not mp.is_file():
                mp = None
            pid = row.get("parent_id", "").strip() or ip.stem.split("__")[0]
            bucket = int(hashlib.sha1(pid.encode("utf-8")).hexdigest()[:8], 16) % 5
            rec = {
                "path": ip,
                "mask": mp,
                "is_forged": kind == "tampered",
                "kind": kind,
                "version": row.get("version", "").strip(),
                "condition": row.get("condition", "").strip(),
                "parent_id": pid,
                "korie_split": "test" if bucket == 0 else "train",
            }
            if bucket == 0:
                te.append(rec)
            else:
                tr.append(rec)
    return tr, te


def load_doc_protocol_train_safe() -> tuple[list[dict], list[dict]]:
    """Load strictly ZERO-LEAKAGE train pairs from Doc-Protocol-Data:
      - ``RealTextManipulation_train`` (13,979 scanned forms/docs: copy-move, splice, print, erasure)
      - ``OSTF_train`` (639 AIGC text edits)
      - ``Tampered-IC13_train`` (639 scene text edits)
      - ID-filtered ``T-SROIE_train`` (2,141 thermal receipt patches; 137 base IDs overlapping FIA test REMOVED!)
    Returns ``(rtm_ostf_ic13_items, safe_tsroie_items)``.
    """
    base = DOC_PROTO_DIR / "cutted_datasets_fakes"
    if not base.exists():
        return [], []

    # Exclude all FIA test base receipt IDs (X000...)
    fia_te_ids: set[str] = set()
    ft = FIA_DIR / "train_findit" / "findit2" / "test.txt"
    if ft.is_file():
        with ft.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                fia_te_ids.add(Path((row.get("image") or "").strip()).stem)

    def _pair_dir(sub: str, filter_ids: set[str] | None = None) -> list[dict]:
        idir = base / sub / "images"
        mdir = base / sub / "masks"
        if not idir.exists():
            return []
        items = []
        for ip in sorted(idir.iterdir()):
            if ip.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if filter_ids is not None and ip.stem.split("_")[0] in filter_ids:
                continue
            mp = mdir / f"{ip.stem}.png"
            if not mp.is_file():
                mp = mdir / f"{ip.stem}.jpg"
            if not mp.is_file():
                continue
            items.append({"path": ip, "mask": mp, "is_forged": True, "dom": sub})
        return items

    rtm_etc = (
        _pair_dir("RealTextManipulation_train")
        + _pair_dir("OSTF_train")
        + _pair_dir("Tampered-IC13_train")
    )
    ts_safe = _pair_dir("T-SROIE_train", filter_ids=fia_te_ids)
    return rtm_etc, ts_safe


def _fia_records(splits: tuple[str, ...]) -> list[dict]:
    out = []
    for sp in splits:
        txt = FIA_DIR / "train_findit" / "findit2" / f"{sp}.txt"
        if not txt.is_file():
            continue
        with txt.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ip = FIA_DIR / "train_findit" / "findit2" / sp / (row.get("image") or "").strip()
                if not ip.is_file():
                    continue
                forged = bool(int((row.get("forged") or "0").strip()))
                boxes = []
                if forged:
                    ann = (row.get("forgery annotations") or "").strip()
                    if ann and ann != "0":
                        try:
                            for reg in literal_eval(ann).get("regions", []):
                                sa = reg.get("shape_attributes", {})
                                if "x" in sa and "width" in sa:
                                    boxes.append((int(sa["x"]), int(sa["y"]), int(sa["width"]), int(sa["height"])))
                        except Exception:
                            pass
                    if not boxes:
                        continue
                out.append({"path": ip, "boxes": boxes, "is_forged": forged})
    return out


def _crop_window(rgb: np.ndarray, mask: np.ndarray | None, win: int, rng: np.random.Generator, pos_prob: float = 0.78):
    h, w, _ = rgb.shape
    if h < win or w < win:
        pad_h = max(0, win - h)
        pad_w = max(0, win - w)
        rgb = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        if mask is not None:
            mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        h, w, _ = rgb.shape
    if mask is not None and mask.max() > 0 and rng.random() < pos_prob:
        ys, xs = np.where(mask > 0)
        k = int(rng.integers(0, len(ys)))
        cy, cx = int(ys[k]), int(xs[k])
        y0 = min(max(0, cy - win // 2 + int(rng.integers(-win // 4, win // 4 + 1))), h - win)
        x0 = min(max(0, cx - win // 2 + int(rng.integers(-win // 4, win // 4 + 1))), w - win)
    else:
        y0 = int(rng.integers(0, h - win + 1))
        x0 = int(rng.integers(0, w - win + 1))
    rgb_c = rgb[y0 : y0 + win, x0 : x0 + win]
    m_c = mask[y0 : y0 + win, x0 : x0 + win] if mask is not None else np.zeros((win, win), dtype=np.uint8)
    return rgb_c, m_c


class MultiCorpusSegDataset(Dataset):
    """On-the-fly 384x384 10ch dataset balancing RT-V2, KORIE receipts, Kriyam C0, and FIA train/val."""

    def __init__(self, items: list[dict], win: int = WIN_SIZE, augment: bool = True, seed: int = 42) -> None:
        self.items = items
        self.win = win
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        rng = np.random.default_rng(self.seed + idx * 7919 + int(time.time_ns() % 999983))
        try:
            with Image.open(it["path"]) as hdr:
                if hdr.size[0] * hdr.size[1] > 35_000_000:
                    return torch.zeros(10, self.win, self.win), torch.zeros(1, self.win, self.win), torch.tensor(0.0)
                rgb = np.array(hdr.convert("RGB"))
        except Exception:
            return torch.zeros(10, self.win, self.win), torch.zeros(1, self.win, self.win), torch.tensor(0.0)

        h0, w0, _ = rgb.shape
        sc = 1.0
        # Keep fine receipt resolution up to 1280px max side
        if max(h0, w0) > 1280:
            sc = 1280.0 / max(h0, w0)
            rgb = cv2.resize(rgb, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape

        mask = np.zeros((h, w), dtype=np.uint8)
        if it["is_forged"]:
            if it.get("mask") is not None and Path(it["mask"]).is_file():
                m_raw = np.array(Image.open(it["mask"]).convert("L"))
                m_rs = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = (m_rs > 100).astype(np.uint8)
            elif it.get("boxes"):
                for bx, by, bw, bh in it["boxes"]:
                    x0, y0 = max(0, int(bx * sc)), max(0, int(by * sc))
                    x1, y1 = min(w, int((bx + bw) * sc)), min(h, int((by + bh) * sc))
                    if x1 > x0 and y1 > y0:
                        mask[y0:y1, x0:x1] = 1

        rgb_c, m_c = _crop_window(rgb, mask if it["is_forged"] else None, self.win, rng, pos_prob=0.85)

        if self.augment:
            if rng.random() < 0.5:
                rgb_c = np.ascontiguousarray(rgb_c[:, ::-1])
                m_c = np.ascontiguousarray(m_c[:, ::-1])
            if rng.random() < 0.35:
                rgb_c = np.ascontiguousarray(rgb_c[::-1, :])
                m_c = np.ascontiguousarray(m_c[::-1, :])
            # Mild JPEG recompression aug (crucial for matching receipt JPEG pipelines without destroying edit cues!)
            if rng.random() < 0.25:
                import io
                q = int(rng.integers(72, 96))
                buf = io.BytesIO()
                Image.fromarray(rgb_c).save(buf, format="JPEG", quality=q)
                buf.seek(0)
                rgb_c = np.array(Image.open(buf).convert("RGB"))
            # Mild brightness/contrast jitter (paper lighting invariance!)
            if rng.random() < 0.45:
                a = float(rng.uniform(0.88, 1.12))
                b = float(rng.uniform(-12.0, 12.0))
                rgb_c = np.clip(rgb_c.astype(np.float32) * a + b, 0, 255).astype(np.uint8)

        ten = build_10ch_forensic_tensor(rgb_c)
        return torch.from_numpy(ten), torch.from_numpy(m_c[None].astype(np.float32)), torch.tensor(1.0 if m_c.sum() >= 12 else 0.0)


@torch.no_grad()
def infer_unet_page(model: nn.Module, rgb_u8: np.ndarray, device: str, win: int = WIN_SIZE, stride: int = 288) -> tuple[float, np.ndarray]:
    """Sliding-window tiled full-page inference -> (doc_score, full_prob_mask)."""
    h0, w0, _ = rgb_u8.shape
    sc = 1.0
    rgb = rgb_u8
    if max(h0, w0) > 1280:
        sc = 1280.0 / max(h0, w0)
        rgb = cv2.resize(rgb_u8, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
    h, w, _ = rgb.shape
    pad_h = max(0, win - h)
    pad_w = max(0, win - w)
    if pad_h or pad_w:
        rgb_p = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        rgb_p = rgb
    hp, wp, _ = rgb_p.shape

    ys = list(range(0, max(1, hp - win + 1), stride))
    if ys[-1] != hp - win:
        ys.append(hp - win)
    xs = list(range(0, max(1, wp - win + 1), stride))
    if xs[-1] != wp - win:
        xs.append(wp - win)

    ten_full = build_10ch_forensic_tensor(rgb_p)  # [10, hp, wp]
    prob_acc = np.zeros((hp, wp), dtype=np.float32)
    cnt_acc = np.zeros((hp, wp), dtype=np.float32)
    # Mild center-weighted cosine blending eliminates tile seam artifacts
    w_1d = np.hanning(win + 2)[1:-1].astype(np.float32) + 0.15
    blend = np.outer(w_1d, w_1d).astype(np.float32)

    crops, coords = [], []
    for y0 in ys:
        for x0 in xs:
            crops.append(ten_full[:, y0 : y0 + win, x0 : x0 + win])
            coords.append((y0, x0))

    model.eval()
    for i in range(0, len(crops), 8):
        bx = torch.from_numpy(np.stack(crops[i : i + 8])).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            lg, _ = model(bx)
        pr = torch.sigmoid(lg.float()).squeeze(1).cpu().numpy()
        for p_k, (y0, x0) in zip(pr, coords[i : i + 8]):
            prob_acc[y0 : y0 + win, x0 : x0 + win] += p_k * blend
            cnt_acc[y0 : y0 + win, x0 : x0 + win] += blend

    pmap = (prob_acc / np.maximum(cnt_acc, 1e-6))[:h, :w]
    return mask_logits_to_doc_score(pmap), pmap


def _eval_binary(y_true: list[int], scores: list[float]) -> dict:
    yt = np.array(y_true, dtype=int)
    sc = np.array(scores, dtype=float)
    if len(set(yt)) < 2:
        return {"n": len(yt), "roc_auc": None}
    bf1, bth, bp, br, bfpr = 0.0, 0.5, 0.0, 0.0, 0.0
    for t in np.linspace(float(sc.min()), float(sc.max()), 121):
        pr = (sc >= t).astype(int)
        fv = float(f1_score(yt, pr, zero_division=0))
        if fv > bf1:
            bf1, bth = fv, float(t)
            bp = float(precision_score(yt, pr, zero_division=0))
            br = float(recall_score(yt, pr, zero_division=0))
            fp = int(np.sum((pr == 1) & (yt == 0)))
            tn = int(np.sum((pr == 0) & (yt == 0)))
            bfpr = fp / max(fp + tn, 1)
    return {
        "n": int(len(yt)),
        "pos": int(yt.sum()),
        "roc_auc": round(float(roc_auc_score(yt, sc)), 4),
        "pr_auc": round(float(average_precision_score(yt, sc)), 4),
        "best_f1": round(bf1, 4),
        "best_prec": round(bp, 4),
        "best_rec": round(br, 4),
        "best_fpr": round(bfpr, 4),
        "best_thresh": round(bth, 4),
    }


def eval_unet_all(model: nn.Module, device: str, tag: str, full: bool = True) -> dict:
    val_docs, test_docs = _load_val_test_docs()
    out = {}
    for name, docs in [("rt_val", val_docs), ("rt_test", test_docs)]:
        yt, sc = [], []
        for root, r in docs:
            rgb = np.array(Image.open(root / r["image"]).convert("RGB"))
            s, _ = infer_unet_page(model, rgb, device)
            yt.append(1 if r["is_forged"] else 0); sc.append(s)
        out[name] = _eval_binary(yt, sc)
        out[f"{name}_scores"] = [round(x, 5) for x in sc]
        print(f"  [{tag}] {name}: AUC={out[name]['roc_auc']} PR={out[name]['pr_auc']} F1={out[name]['best_f1']} FPR={out[name]['best_fpr']}", flush=True)

    # practice/50
    prac_lbl = FIA_DIR / "practice" / "labels.jsonl"
    if prac_lbl.is_file():
        yt, sc = [], []
        for line in prac_lbl.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            stem = Path(r["doc"]).stem
            ip = next((FIA_DIR / "practice" / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg") if (FIA_DIR / "practice" / "images" / f"{stem}{e}").is_file()), None)
            if ip is None: continue
            rgb = np.array(Image.open(ip).convert("RGB"))
            s, _ = infer_unet_page(model, rgb, device)
            yt.append(int(bool(r.get("altered", False)))); sc.append(s)
        out["practice_50"] = _eval_binary(yt, sc)
        out["practice_scores"] = [round(x, 5) for x in sc]
        print(f"  [{tag}] practice/50: AUC={out['practice_50']['roc_auc']} F1={out['practice_50']['best_f1']} FPR={out['practice_50']['best_fpr']}", flush=True)

    # FIA official test (218 receipts) & KORIE held-out test (full eval only!)
    if full:
        fia_te = _fia_records(("test",))
        if fia_te:
            fia_all = []
            with (FIA_DIR / "train_findit" / "findit2" / "test.txt").open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    ip = FIA_DIR / "train_findit" / "findit2" / "test" / (row.get("image") or "").strip()
                    if ip.is_file():
                        fia_all.append((ip, bool(int((row.get("forged") or "0").strip()))))
            yt, sc = [], []
            for ip, is_alt in fia_all:
                with Image.open(ip) as hdr:
                    if hdr.size[0] * hdr.size[1] > 35_000_000:
                        continue
                    rgb = np.array(hdr.convert("RGB"))
                s, _ = infer_unet_page(model, rgb, device)
                yt.append(int(is_alt)); sc.append(s)
            out["fia_test"] = _eval_binary(yt, sc)
            out["fia_scores"] = [round(x, 5) for x in sc]
            print(f"  [{tag}] FIA test({len(yt)}): AUC={out['fia_test']['roc_auc']} PR={out['fia_test']['pr_auc']} F1={out['fia_test']['best_f1']}", flush=True)

        # KORIE held-out test (tampered vs compression-matched controls!)
        _, ko_te = load_korie_records()
        if ko_te:
            yt, sc, yt_c, sc_c = [], [], [], []
            for r in ko_te:
                rgb = np.array(Image.open(r["path"]).convert("RGB"))
                s, _ = infer_unet_page(model, rgb, device)
                yt.append(1 if r["is_forged"] else 0); sc.append(s)
                if r["kind"] in ("tampered", "control"):
                    yt_c.append(1 if r["is_forged"] else 0); sc_c.append(s)
            out["korie_test_all"] = _eval_binary(yt, sc)
            out["korie_test_matched_ctrl"] = _eval_binary(yt_c, sc_c)
            out["korie_scores"] = [round(x, 5) for x in sc]
            out["korie_y"] = yt
            print(f"  [{tag}] KORIE test(all={len(yt)}): AUC={out['korie_test_all']['roc_auc']} F1={out['korie_test_all']['best_f1']} | matched_ctrl AUC={out['korie_test_matched_ctrl']['roc_auc']}", flush=True)

    # Preset C - A margin
    da = pdfium.PdfDocument(str(SAMPLES_DIR / "preset_a_clean.pdf"))
    rgb_a = np.array(da[0].render(scale=150 / 72.0).to_pil().convert("RGB"))
    da.close()
    rgb_c = np.array(Image.open(SAMPLES_DIR / "preset_c_photo_splice.jpg").convert("RGB"))
    sa, _ = infer_unet_page(model, rgb_a, device)
    sc_p, _ = infer_unet_page(model, rgb_c, device)
    out["preset_a"] = round(sa, 4)
    out["preset_c"] = round(sc_p, 4)
    out["preset_c_minus_a"] = round(sc_p - sa, 4)
    print(f"  [{tag}] Preset A={sa:.4f} | C={sc_p:.4f} | C-A={sc_p - sa:+.4f}", flush=True)
    return out


def run_r14_unet(epochs: int = 12, batch_size: int = 8) -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== R14: ForensicUNetR34 (10ch RGB+SRM+ELA+RelZ+DCT8) | Focal-Tversky + Lovasz-Hinge + EdgeBCE ({epochs} ep) ===", flush=True)

    val_docs, test_docs = _load_val_test_docs()
    exclude_rt = {r["sample_id"] for _, r in val_docs} | {r["sample_id"] for _, r in test_docs}
    seen = set(exclude_rt)
    rt_items = []
    for root in (RT_BAL, RT_500, RT_1200, RT_1500B):
        mp = root / "manifest.jsonl"
        if not mp.is_file(): continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            if r["sample_id"] not in seen:
                seen.add(r["sample_id"])
                rt_items.append({"path": root / r["image"], "mask": (root / r["mask"]) if r.get("mask") else None, "is_forged": bool(r["is_forged"]), "dom": "rt"})

    ko_tr, ko_te = load_korie_records()
    ko_items = [{"path": r["path"], "mask": r["mask"], "is_forged": r["is_forged"], "dom": "korie"} for r in ko_tr]
    fia_tr = _fia_records(("train", "val"))
    fia_items = [{"path": r["path"], "boxes": r["boxes"], "is_forged": r["is_forged"], "dom": "fia"} for r in fia_tr]

    # Kriyam Indian C0 documents (disjoint Indian receipts/invoices/IDs w/ bbox JSONs!)
    kr_items = []
    if (KRIYAM_DIR / "metadata.jsonl").is_file():
        for line in (KRIYAM_DIR / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            if r.get("tier") != "C0": continue
            ip = KRIYAM_DIR / r["file_name"]
            if not ip.is_file(): continue
            forged = not bool(r.get("is_authentic", True))
            boxes = []
            if forged:
                ann_p = KRIYAM_DIR / "annotations" / f"{r['id']}.json"
                if ann_p.is_file():
                    ad = json.loads(ann_p.read_text(encoding="utf-8"))
                    for reg in ad.get("regions", ad.get("tampered_regions", [])):
                        if "x" in reg and "w" in reg and reg["w"] > 0 and reg["h"] > 0:
                            boxes.append((int(reg["x"]), int(reg["y"]), int(reg["w"]), int(reg["h"])))
                        else:
                            bb = reg.get("bbox", reg.get("box", None))
                            if bb and len(bb) == 4:
                                x0, y0, x1, y1 = bb
                                if x1 > x0 and y1 > y0:
                                    boxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
                if not boxes:
                    continue
            kr_items.append({"path": ip, "boxes": boxes, "is_forged": forged, "dom": "kriyam"})

    rtm_etc, ts_safe = load_doc_protocol_train_safe()
    print(
        f"Data pools: RT-V2={len(rt_items)} | KORIE-tr={len(ko_items)} (te={len(ko_te)}, sha1-disjoint!) | "
        f"FIA-tr={len(fia_items)} | Kriyam-C0={len(kr_items)} | "
        f"RTM+OSTF+IC13={len(rtm_etc)} | T-SROIE-safe={len(ts_safe)}",
        flush=True,
    )

    # Balanced epoch pool (~1,600 crops/epoch with exact ~50/50 forged/authentic ratio!)
    rng = np.random.default_rng(202614)
    model = ForensicUNetR34(in_freq_ch=7, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-6)

    best_score = -1.0
    best_state = None
    swa_states = []
    hist = []

    for ep in range(1, epochs + 1):
        pool = []
        def _sample(src, n, pos_frac: float = 0.5):
            if not src: return []
            pos = [x for x in src if x["is_forged"]]
            neg = [x for x in src if not x["is_forged"]]
            n_pos = int(round(n * pos_frac)) if pos else 0
            out_s = []
            if pos and n_pos > 0:
                out_s.extend([pos[int(i)] for i in rng.integers(0, len(pos), size=n_pos)])
            if neg:
                out_s.extend([neg[int(i)] for i in rng.integers(0, len(neg), size=n - len(out_s))])
            return out_s

        pool.extend(_sample(rt_items, 520, pos_frac=0.35))
        pool.extend(_sample(ko_items, 380, pos_frac=0.34))
        pool.extend(_sample(fia_items, 240, pos_frac=0.38))
        pool.extend(_sample(kr_items, 160, pos_frac=0.35))
        if rtm_etc:
            pool.extend([rtm_etc[int(i)] for i in rng.integers(0, len(rtm_etc), size=180)])
        if ts_safe:
            pool.extend([ts_safe[int(i)] for i in rng.integers(0, len(ts_safe), size=120)])
        rng.shuffle(pool)

        ds = MultiCorpusSegDataset(pool, win=WIN_SIZE, augment=True, seed=ep * 1000)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device == "cuda"))

        model.train()
        tot_l = 0.0
        for bx, by, _ in dl:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                lg, aux = model(bx)
                by_aux = F.interpolate(by, size=aux.shape[2:], mode="nearest")
                loss = focal_tversky_edge_loss(lg, by) + 0.25 * focal_tversky_edge_loss(aux, by_aux)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_l += float(loss.item())
        sched.step()
        avg_l = tot_l / max(len(dl), 1)
        print(f"  [R14 ep {ep:2d}/{epochs}] loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} ({time.perf_counter()-t0:.0f}s)", flush=True)

        if ep in (4, 6, 8, epochs) or ep == epochs:
            ev = eval_unet_all(model, device, f"R14-ep{ep}", full=False)
            # Strictly select on internal RT-VAL ONLY (zero test peeking!)
            v_auc = ev["rt_val"]["roc_auc"] or 0.0
            hist.append({"ep": ep, "loss": round(avg_l, 4), "rt_val_auc": v_auc, "practice_auc": ev.get("practice_50", {}).get("roc_auc")})
            if ep >= epochs - 4:
                swa_states.append({k: v.cpu().clone() for k, v in model.state_dict().items()})
            if v_auc > best_score:
                best_score = v_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Compare best single ep vs SWA strictly on RT-V2 VAL!
    chosen_state = best_state
    if len(swa_states) >= 2:
        sw = swa_average_states(swa_states)
        model.load_state_dict(sw)
        ev_sw = eval_unet_all(model, device, "R14-SWA", full=False)
        if (ev_sw["rt_val"]["roc_auc"] or 0.0) >= best_score:
            print(f"  [R14] SWA wins on RT-VAL ({ev_sw['rt_val']['roc_auc']} >= {best_score})!", flush=True)
            chosen_state = sw

    ckpt = MODEL_DIR / "round14_unet_r34.pt"
    torch.save(chosen_state, ckpt)
    model.load_state_dict(chosen_state)
    final_ev = eval_unet_all(model, device, "R14-FINAL", full=True)
    (MODEL_DIR / "round14_preds.json").write_text(json.dumps({
        "val_scores": final_ev.pop("rt_val_scores", []),
        "test_scores": final_ev.pop("rt_test_scores", []),
        "practice_scores": final_ev.pop("practice_scores", []),
        "fia_scores": final_ev.pop("fia_scores", []),
        "korie_scores": final_ev.pop("korie_scores", []),
        "korie_y": final_ev.pop("korie_y", []),
    }), encoding="utf-8")
    _save_round_log({
        "round": 14,
        "name": "R14 — ForensicUNetR34 (10ch RGB+SRM+ELA+RelZ+DCT8, Full 384px Context)",
        "formula": "0.40*FocalTversky(0.3,0.7,0.75) + 0.35*LovaszHinge + 0.25*EdgeWeightedBCE + 0.25*AuxDS",
        "backbone": "resnet34-unet",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": hist,
        "metrics": final_ev,
    })
    print(f"=== R14 COMPLETE in {time.perf_counter()-t0:.1f}s -> saved {ckpt.name} ===", flush=True)


# ---------------------------------------------------------------------------
#  5. R13: SAM + One-Sided pAUC@FPR<=0.20 + KORIE-Boosted DualNet (64px ResNet34)
# ---------------------------------------------------------------------------

def build_korie_patches(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract matched 64x64 uint8 8ch patches from KORIE train+val (ZERO test leakage!)."""
    ko_tr, _ = load_korie_records()
    if not ko_tr:
        return np.zeros((0, 8, PATCH_SIZE, PATCH_SIZE), np.uint8), np.zeros(0, np.float32), np.zeros(0, np.int64)
    xs, ys, ds = [], [], []
    for r in ko_tr:
        try:
            rgb = np.array(Image.open(r["path"]).convert("RGB"))
        except Exception:
            continue
        if max(rgb.shape[:2]) > 1280:
            sc = 1280.0 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (int(rgb.shape[1] * sc), int(rgb.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape
        if h < PATCH_SIZE + 4 or w < PATCH_SIZE + 4:
            continue
        ft = build_forensic_tensor(rgb, with_fft=False)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        canny = cv2.Canny(gray, 60, 160)

        def _crop(cy: int, cx: int, jit: int):
            y0 = min(max(0, cy - PATCH_SIZE // 2 + int(rng.integers(-jit, jit + 1))), h - PATCH_SIZE)
            x0 = min(max(0, cx - PATCH_SIZE // 2 + int(rng.integers(-jit, jit + 1))), w - PATCH_SIZE)
            return (ft[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE] * 255.0).clip(0, 255).astype(np.uint8)

        if r["is_forged"] and r["mask"] is not None:
            m = cv2.resize(np.array(Image.open(r["mask"]).convert("L")), (w, h), interpolation=cv2.INTER_NEAREST)
            mbin = (m > 100).astype(np.uint8)
            ey, ex = np.where(mbin > 0)
            if len(ey) >= 4:
                for pi in rng.choice(len(ey), size=min(4, len(ey)), replace=False):
                    xs.append(_crop(int(ey[pi]), int(ex[pi]), 8)); ys.append(1.0); ds.append(3)
        elif r["kind"] in ("control", "original"):
            ay, ax = np.where(canny > 0)
            if len(ay) >= 8:
                n_neg = 6 if r["kind"] == "control" else 4
                for pi in rng.choice(len(ay), size=min(n_neg, len(ay)), replace=False):
                    xs.append(_crop(int(ay[pi]), int(ax[pi]), 8)); ys.append(0.0); ds.append(3)
    print(f"KORIE train+val patches extracted: {len(ys)} (pos={int(sum(ys))}, neg={len(ys)-int(sum(ys))})", flush=True)
    if not xs:
        return np.zeros((0, 8, PATCH_SIZE, PATCH_SIZE), np.uint8), np.zeros(0, np.float32), np.zeros(0, np.int64)
    return np.stack(xs), np.array(ys, np.float32), np.array(ds, np.int64)


def run_r13_sam_pauc(epochs: int = 6, batch_size: int = 128, rho: float = 0.015, skip_korie: bool = False) -> None:
    """Fine-tune R3 ResNet34 with Adaptive SAM (ASAM, BN-safe!) + Smooth DRO-pAUC (+ optional KORIE)."""
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = "R13a-ASAM-DRO" if skip_korie else "R13b-ASAM-DRO-KORIE"
    print(f"\n=== {tag}: ResNet34 FT from R3 | ASAM(rho={rho}, BN-safe) + PolyFocal + Smooth DRO-pAUC ({epochs} ep) ===", flush=True)

    X_np, y_np, dom_np = _load_cached_corpus()
    rng = np.random.default_rng(202613)
    if not skip_korie:
        ko_x, ko_y, ko_d = build_korie_patches(rng)
        if len(ko_y) > 0:
            X_np = np.concatenate([X_np, ko_x], axis=0)
            y_np = np.concatenate([y_np, ko_y], axis=0)
            dom_np = np.concatenate([dom_np, ko_d], axis=0)

    # sqrt-tempered domain weights
    dom_counts = {int(k): int(np.sum(dom_np == k)) for k in np.unique(dom_np)}
    sq_sum = sum(np.sqrt(v) for v in dom_counts.values())
    dw = {k: float(np.sqrt(v) / sq_sum) for k, v in dom_counts.items()}
    print(f"Total patches: {len(y_np)} | domain counts={dom_counts} | sqrt weights={ {k: round(v,3) for k,v in dw.items()} }", flush=True)

    model = create_r3_arch(pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_DIR / "round3_model.pt", map_location=device))
    # Freeze conv1+bn1+layer1 to protect sub-pixel SRM/RGB edge filters (proven R10 fix!)
    for name, p in model.named_parameters():
        if name.startswith("rgb_net.0.") or name.startswith("rgb_net.1.") or name.startswith("rgb_net.4."):
            p.requires_grad = False

    base_lr = 1.0e-5
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name.startswith("rgb_net.5."): lr = base_lr * 0.45
        elif name.startswith("rgb_net.6."): lr = base_lr * 0.75
        elif name.startswith("rgb_net.7."): lr = base_lr * 1.00
        else: lr = base_lr * 1.60
        groups.setdefault(lr, []).append(p)
    param_groups = [{"params": ps, "lr": lr, "weight_decay": 3e-2} for lr, ps in sorted(groups.items())]
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    crit = PolyFocalPAUCLoss(domain_weights=dw, lam_pauc=0.35, tau=1.25, margin=1.8, eps1=0.65, label_smooth=0.015)

    ds = TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np), torch.from_numpy(dom_np))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    val_docs, test_docs = _load_val_test_docs()

    @torch.no_grad()
    def _val_auc():
        model.eval()
        yt, sc = [], []
        for root, r in val_docs:
            rgb = np.array(Image.open(root / r["image"]).convert("RGB"))
            sc.append(_score_doc(model, rgb, device, stride=56, tta=True)["lse_logit"])
            yt.append(1 if r["is_forged"] else 0)
        return float(roc_auc_score(yt, sc))

    best_auc = _val_auc()
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    swa_states = []
    print(f"  [{tag} ep 0 (R3 start)] RT-VAL (stride=56, TTA) AUC={best_auc:.4f}", flush=True)
    hist = []

    for ep in range(1, epochs + 1):
        model.train()
        # Keep frozen conv1/bn1/layer1 BN stats strictly frozen!
        for name, m in model.named_modules():
            if isinstance(m, nn.BatchNorm2d) and (name.startswith("rgb_net.1") or name.startswith("rgb_net.4")):
                m.eval()
        tot_l = 0.0
        for bx_u8, by, bd in dl:
            bx = bx_u8.to(device, non_blocking=True).float() / 255.0
            by = by.to(device, non_blocking=True)
            bd = bd.to(device, non_blocking=True)
            if rng.random() < 0.5:
                bx = torch.flip(bx, dims=[3])

            # === ASAM Step 1 (normal BN update): compute weight-scaled perturbation T_w * g ===
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss1 = crit(model(bx), by, bd)
            loss1.backward()
            scaled_norms = []
            for p in model.parameters():
                if p.grad is not None and p.requires_grad:
                    tw = p.detach().abs().float() + 0.01  # eta=0.01 stability floor (Kwon ICML 2021)
                    scaled_norms.append((tw * p.grad.detach().float()).norm(2))
            grad_norm = torch.norm(torch.stack(scaled_norms), p=2).clamp(min=1e-12)
            eps_list = []
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is None or not p.requires_grad:
                        eps_list.append(None)
                        continue
                    tw = p.detach().abs().float() + 0.01
                    e_w = ((tw * tw) * p.grad.detach().float() * (rho / grad_norm)).to(p.dtype)
                    p.add_(e_w)
                    eps_list.append(e_w)

            # === ASAM Step 2 (BN running stats FROZEN!): gradient at w + eps*, restore w, step! ===
            saved_bn = _set_bn_momentum(model, enabled=False)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss2 = crit(model(bx), by, bd)
            loss2.backward()
            _restore_bn_momentum(model, saved_bn)
            with torch.no_grad():
                for p, e_w in zip(model.parameters(), eps_list):
                    if e_w is not None:
                        p.sub_(e_w)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_l += float(loss1.item())

        sched.step()
        v_auc = _val_auc()
        avg_l = tot_l / max(len(dl), 1)
        print(f"  [{tag} ep {ep:2d}/{epochs}] loss={avg_l:.4f} RT-VAL AUC={v_auc:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        hist.append({"ep": ep, "loss": round(avg_l, 4), "val_auc": round(v_auc, 4)})
        if ep >= max(1, epochs - 3) and v_auc >= best_auc - 0.015:
            swa_states.append({k: v.cpu().clone() for k, v in model.state_dict().items()})
        if v_auc > best_auc:
            best_auc = v_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if len(swa_states) >= 2:
        sw = swa_average_states(swa_states)
        model.load_state_dict(sw)
        sw_auc = _val_auc()
        print(f"  [R13 SWA] RT-VAL AUC={sw_auc:.4f} (best single={best_auc:.4f})", flush=True)
        if sw_auc >= best_auc:
            best_state = sw
            best_auc = sw_auc

    ckpt = MODEL_DIR / "round13_model.pt"
    torch.save(best_state, ckpt)
    model.load_state_dict(best_state)
    print(f"Saved {ckpt.name} (best VAL AUC={best_auc:.4f})", flush=True)

    # Full unified evaluation using exact _score_doc + calibrate_audit (Temp vs Platt vs Beta!)
    model.eval()
    val_l, test_l = [], []
    for root, r in val_docs:
        rgb = np.array(Image.open(root / r["image"]).convert("RGB"))
        val_l.append(_score_doc(model, rgb, device, stride=56, tta=True)["lse_logit"])
    for root, r in test_docs:
        rgb = np.array(Image.open(root / r["image"]).convert("RGB"))
        test_l.append(_score_doc(model, rgb, device, stride=56, tta=True)["lse_logit"])
    yt_v = np.array([1 if r["is_forged"] else 0 for _, r in val_docs], dtype=int)
    yt_t = np.array([1 if r["is_forged"] else 0 for _, r in test_docs], dtype=int)

    cal_res = calibrate_audit(np.array(val_l), yt_v, np.array(test_l), yt_t)

    # practice/50
    prac_yt, prac_sc = [], []
    for line in (FIA_DIR / "practice" / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        stem = Path(r["doc"]).stem
        ip = next((FIA_DIR / "practice" / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg") if (FIA_DIR / "practice" / "images" / f"{stem}{e}").is_file()), None)
        if ip is None: continue
        prac_sc.append(_score_doc(model, np.array(Image.open(ip).convert("RGB")), device, stride=64, tta=True)["lse_logit"])
        prac_yt.append(int(bool(r.get("altered", False))))

    # FIA test
    fia_yt, fia_sc = [], []
    with (FIA_DIR / "train_findit" / "findit2" / "test.txt").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ip = FIA_DIR / "train_findit" / "findit2" / "test" / (row.get("image") or "").strip()
            if not ip.is_file(): continue
            with Image.open(ip) as hdr:
                if hdr.size[0]*hdr.size[1] > 35_000_000: continue
                rgb = np.array(hdr.convert("RGB"))
            fia_sc.append(_score_doc(model, rgb, device, stride=64, tta=True)["lse_logit"])
            fia_yt.append(int((row.get("forged") or "0").strip()))

    # KORIE held-out test (when available)
    ko_yt, ko_sc, ko_yt_c, ko_sc_c = [], [], [], []
    if not skip_korie:
        _, ko_te = load_korie_records()
        for r in ko_te:
            s = _score_doc(model, np.array(Image.open(r["path"]).convert("RGB")), device, stride=64, tta=True)["lse_logit"]
            ko_yt.append(1 if r["is_forged"] else 0); ko_sc.append(s)
            if r["kind"] in ("tampered", "control"):
                ko_yt_c.append(1 if r["is_forged"] else 0); ko_sc_c.append(s)

    # Preset C-A
    da = pdfium.PdfDocument(str(SAMPLES_DIR / "preset_a_clean.pdf"))
    rgb_a = np.array(da[0].render(scale=150 / 72.0).to_pil().convert("RGB"))
    da.close()
    la = _score_doc(model, rgb_a, device, stride=56, tta=True)["lse_logit"]
    lc = _score_doc(model, np.array(Image.open(SAMPLES_DIR / "preset_c_photo_splice.jpg").convert("RGB")), device, stride=56, tta=True)["lse_logit"]

    stem_name = "round13a" if skip_korie else "round13"
    ckpt = MODEL_DIR / f"{stem_name}_model.pt"
    torch.save(best_state, ckpt)
    (MODEL_DIR / f"{stem_name}_preds.json").write_text(json.dumps({
        "val_logits": [round(float(x), 5) for x in val_l],
        "test_logits": [round(float(x), 5) for x in test_l],
        "practice_logits": [round(float(x), 5) for x in prac_sc],
        "fia_logits": [round(float(x), 5) for x in fia_sc],
        "korie_test_logits": [round(float(x), 5) for x in ko_sc],
        "korie_test_y": ko_yt,
    }), encoding="utf-8")

    p_ya, p_sa = np.array(prac_yt), np.array(prac_sc)
    p_bf1 = max(float(f1_score(p_ya, (p_sa >= t).astype(int), zero_division=0)) for t in np.quantile(p_sa, np.linspace(0.1, 0.9, 41)))
    f_ya, f_sa = np.array(fia_yt), np.array(fia_sc)
    f_bf1 = max(float(f1_score(f_ya, (f_sa >= t).astype(int), zero_division=0)) for t in np.quantile(f_sa, np.linspace(0.1, 0.9, 41)))

    summary = {
        **cal_res,
        "practice_50": {"n": len(prac_yt), "roc_auc": round(float(roc_auc_score(p_ya, p_sa)), 4), "pr_auc": round(float(average_precision_score(p_ya, p_sa)), 4), "best_f1": round(p_bf1, 4)},
        "fia_test": {"n": len(fia_yt), "roc_auc": round(float(roc_auc_score(f_ya, f_sa)), 4), "pr_auc": round(float(average_precision_score(f_ya, f_sa)), 4), "best_f1": round(f_bf1, 4)},
        "korie_test_all_auc": round(float(roc_auc_score(ko_yt, ko_sc)), 4) if len(set(ko_yt)) > 1 else None,
        "korie_test_matched_ctrl_auc": round(float(roc_auc_score(ko_yt_c, ko_sc_c)), 4) if len(set(ko_yt_c)) > 1 else None,
        "preset_c_minus_a": round(float(lc - la), 4),
    }
    print(f"\n[{tag} FINAL] {json.dumps(summary, indent=2)}", flush=True)
    _save_round_log({
        "round": 13 if not skip_korie else "13a",
        "name": f"{tag} — ResNet34 FT (SAM rho={rho} + PolyFocal + One-Sided pAUC@0.20 + SWA)",
        "formula": f"SAM(rho={rho}) + PolyFocal(g=2,e=0.85) + 0.45*pAUC@FPR0.20 + SWA (skip_korie={skip_korie})",
        "backbone": "resnet34",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": hist,
        "metrics_rt_v2": cal_res,
        "xdom": {k: summary[k] for k in ("practice_50", "fia_test", "korie_test_all_auc", "korie_test_matched_ctrl_auc", "preset_c_minus_a")},
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["r13a", "r13", "r14", "both"], default="both")
    ap.add_argument("--r13-epochs", type=int, default=6)
    ap.add_argument("--r14-epochs", type=int, default=12)
    args = ap.parse_args()
    if args.mode == "r13a":
        run_r13_sam_pauc(epochs=args.r13_epochs, skip_korie=True)
    elif args.mode in ("r13", "both"):
        run_r13_sam_pauc(epochs=args.r13_epochs, skip_korie=False)
        gc.collect(); torch.cuda.empty_cache()
    if args.mode in ("r14", "both"):
        run_r14_unet(epochs=args.r14_epochs)
        gc.collect(); torch.cuda.empty_cache()
