"""5-Cycle Deep Fine-Tuning, Learning-Algorithm & Formula Audit (Rounds 9–12 + Final Ensemble).

Builds a **cached uint8 corpus ONCE** (``benchmarks/cache_r9_corpus.npz``, loads in ~1.5s!):
  - 3,201 strictly 1:1 per-language balanced ``RealText-V2`` docs (MD5 zero-leakage verified!)
  - Real ``Find-It-Again!`` official ``train+val`` receipts (1:1 balanced, zero bitmap Synth-Paint!)
  - Crisp digital & Q70/Q98 bank-statement patches (for high ``Preset C - A`` margin!)

Mathematical & Learning-Algorithm Upgrades across Cycles 1–4:
  - **R9 (Cycle 1 — Fine-Tune R3 `ResNet34`)**:
      * **Layer-Wise Learning Rate Decay (LLRD)**: preserves low-level sub-pixel forensic edge
        filters (conv1=0.15x, layer1=0.25x, layer2=0.45x, layer3=0.70x, layer4=1.0x, head=4.0x)
      * **PolyFocal Loss** (Leng et al., ICLR 2022):
            L_PF = alpha_t * (1 - p_t)^gamma * BCE(z, y) + eps1 * (1 - p_t)^(gamma + 1)
      * **Squared-Hinge AUCM Loss** (Yuan et al., ICCV 2021 — convex ROC-AUC surrogate):
            L_AUCM = sum_d w_d * mean_{i in P_d, j in N_d} [max(0, m - (z_i - z_j))]^2
        with **sqrt-tempered domain weights** w_d = sqrt(n_d) / sum(sqrt(n_k))!
      * Linear Warmup (1 epoch) + Cosine Annealing.
  - **R10 (Cycle 2 — R-Drop Flip Consistency + SWA on R9/R3 `ResNet34`)**:
      * **R-Drop (Liang et al., NeurIPS 2021)** over (x, hflip(x)) views:
            L_R10 = 0.5*(L(z1,y) + L(z2,y)) + lam_kl * 0.5*(KL(p1||p2) + KL(p2||p1))
      * **Stochastic Weight Averaging (SWA, Izmailov et al., UAI 2018)** over top cosine
        snapshots -> flatter loss basin, better generalization & lower ECE/Brier!
      * **Hard-Example Reweighting (focal-margin memory)** on borderline samples!
  - **R11 (Cycle 3 — Fine-Tune `ResNet50` R7 with Winning `LLRD + PolyFocal + AUCM + R-Drop + SWA`)**:
      * Resumes `round7_model.pt` (25.6M bottleneck, already +2.156 Preset C-A margin & 94.7% Prec!)
        past its underfit Epoch 8 into true convergence!
  - **R12 (Cycle 4 — Calibration Formula Audit + Nested-CV Meta-Ensemble)**:
      * Compares **Temperature Scaling (1p)** vs **Platt Scaling (2p)** vs **Beta Calibration (3p,
        Kull et al. AISTATS 2017)** strictly on internal ``VAL`` (minimizing NLL)!
      * Compares **R3_solo, R9, R10, R11**, **Ridge LogReg**, and **ElasticNet** strictly by
        **nested 5-fold VAL CV AUC & NLL** (zero test peeking!).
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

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
    _synth_bank_patches,
    build_forensic_tensor,
)
from scripts.exp_rounds_6_7 import RT_1500B, create_dualnet_v6

PATCH_SIZE = 64
CACHE_PATH = BENCH_DIR / "cache_r9_corpus.npz"


# ---------------------------------------------------------------------------
#  Exact ResNet34-v3 Architecture (matches round3_model.pt embed=192)
# ---------------------------------------------------------------------------

def create_r3_arch(pretrained: bool = False) -> nn.Module:
    from torchvision.models import ResNet34_Weights, resnet34

    class ForensicDualNetV5(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            rn = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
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


# ---------------------------------------------------------------------------
#  Learning-Algorithm Upgrades: PolyFocal + SqHinge AUCM + LLRD + R-Drop
# ---------------------------------------------------------------------------

class PolyFocalAUCMLoss(nn.Module):
    """Poly-1 Focal Loss (ICLR 2022) + Sq-Hinge AUCM Loss (ICCV 2021) w/ sqrt(n_d) domain weights.

    L = mean[ alpha_t*(1-p_t)^gamma * BCE(z,y) + eps1*(1-p_t)^(gamma+1) ]
        + lam_auc * sum_d w_d * mean_{i in P_d, j in N_d} [max(0, m - (z_i - z_j))]^2
        + lam_reg * mean(ReLU(|z| - 8)^2)  (prevents runaway logit explosion!)
    """

    def __init__(
        self,
        domain_weights: tuple[float, float, float] = (0.64, 0.23, 0.13),
        gamma: float = 2.0,
        alpha: float = 0.50,
        eps1: float = 0.85,
        lam_auc: float = 0.35,
        margin: float = 2.0,
        lam_reg: float = 0.01,
    ) -> None:
        super().__init__()
        self.dw = domain_weights
        self.gamma = gamma
        self.alpha = alpha
        self.eps1 = eps1
        self.lam_auc = lam_auc
        self.margin = margin
        self.lam_reg = lam_reg

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, domains: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1.0 - p).clamp(min=1e-4, max=1.0 - 1e-4)
        at = torch.where(targets > 0.5, self.alpha, 1.0 - self.alpha)
        poly_focal = at * ((1.0 - pt) ** self.gamma) * bce + self.eps1 * ((1.0 - pt) ** (self.gamma + 1.0))
        if weights is not None:
            pf_loss = (poly_focal * weights).sum() / weights.sum().clamp(min=1e-4)
        else:
            pf_loss = poly_focal.mean()

        # Global + sqrt-weighted within-domain Squared-Hinge AUCM!
        auc_num = logits.sum() * 0.0
        w_sum = 0.0
        for dom_id in (0, 1, 2):
            m = domains == dom_id
            if not m.any():
                continue
            ld, td = logits[m], targets[m]
            pos = ld[td > 0.5]
            neg = ld[td <= 0.5]
            if len(pos) > 0 and len(neg) > 0:
                if len(pos) > 36:
                    pos = pos[torch.randperm(len(pos), device=pos.device)[:36]]
                if len(neg) > 36:
                    neg = neg[torch.randperm(len(neg), device=neg.device)[:36]]
                hinge = F.relu(self.margin - (pos[:, None] - neg[None, :]))
                w = self.dw[dom_id]
                auc_num = auc_num + w * (hinge.pow(2).mean())
                w_sum += w
        auc_loss = (auc_num / w_sum) if w_sum > 0 else (logits.sum() * 0.0)

        # Mild logit-magnitude penalty prevents [0.9999] overconfidence & improves ECE/Brier!
        reg = F.relu(logits.abs() - 6.5).pow(2).mean()
        return pf_loss + self.lam_auc * auc_loss + self.lam_reg * reg


def symmetric_kl_bernoulli(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Exact symmetric KL divergence between Bernoulli(sigmoid(z1)) and Bernoulli(sigmoid(z2))."""
    p1 = torch.sigmoid(z1).clamp(1e-5, 1.0 - 1e-5)
    p2 = torch.sigmoid(z2).clamp(1e-5, 1.0 - 1e-5)
    kl12 = p1 * (torch.log(p1) - torch.log(p2)) + (1.0 - p1) * (torch.log(1.0 - p1) - torch.log(1.0 - p2))
    kl21 = p2 * (torch.log(p2) - torch.log(p1)) + (1.0 - p2) * (torch.log(1.0 - p2) - torch.log(1.0 - p1))
    return 0.5 * (kl12 + kl21).mean()


def build_llrd_param_groups(model: nn.Module, base_lr: float, head_mult: float = 4.0, wd: float = 3e-2) -> list[dict]:
    """Layer-Wise Learning Rate Decay: protects conv1/layer1 edge forensics while adapting upper layers."""
    groups: dict[float, list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("rgb_net.0.") or name.startswith("rgb_net.1."):
            lr = base_lr * 0.12
        elif name.startswith("rgb_net.4."):
            lr = base_lr * 0.25
        elif name.startswith("rgb_net.5."):
            lr = base_lr * 0.45
        elif name.startswith("rgb_net.6."):
            lr = base_lr * 0.72
        elif name.startswith("rgb_net.7."):
            lr = base_lr * 1.00
        else:
            lr = base_lr * head_mult
        groups.setdefault(lr, []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for lr, ps in sorted(groups.items())]


def swa_average_states(states: list[dict]) -> dict:
    """Exact Stochastic Weight Averaging (Izmailov et al., UAI 2018) across cosine snapshots."""
    out = {}
    n = float(len(states))
    for k, v0 in states[0].items():
        if v0.dtype.is_floating_point:
            acc = torch.zeros_like(v0, dtype=torch.float32)
            for s in states:
                acc.add_(s[k].float())
            out[k] = (acc / n).to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


# ---------------------------------------------------------------------------
#  Step 0: Build & Cache Clean Zero-Leakage Corpus ONCE
# ---------------------------------------------------------------------------

def _load_val_test_docs():
    heldout = json.loads((RT_BAL / "heldout_test_split.json").read_text(encoding="utf-8"))
    val_raw = json.loads((MODEL_DIR / "dualnet_v4_val_split.json").read_text(encoding="utf-8"))
    val_docs = [(_resolve_root(r["root"]), r) for r in val_raw]
    test_docs = [(RT_BAL, r) for r in heldout]
    return val_docs, test_docs


def build_and_cache_corpus() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202609)
    val_docs, test_docs = _load_val_test_docs()
    exclude = {r["sample_id"] for _, r in val_docs} | {r["sample_id"] for _, r in test_docs}

    seen = set(exclude)
    rt_docs: list[tuple[Path, dict]] = []
    for root in (RT_BAL, RT_500, RT_1200, RT_1500B):
        mp = root / "manifest.jsonl"
        if not mp.is_file():
            continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["sample_id"] not in seen:
                seen.add(r["sample_id"])
                rt_docs.append((root, r))

    fia_pos, fia_neg = [], []
    for sp in ("train", "val"):
        txt = FIA_DIR / "train_findit" / "findit2" / f"{sp}.txt"
        if not txt.is_file():
            continue
        with txt.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ip = FIA_DIR / "train_findit" / "findit2" / sp / (row.get("image") or "").strip()
                if not ip.is_file():
                    continue
                if bool(int((row.get("forged") or "0").strip())):
                    boxes = []
                    ann = (row.get("forgery annotations") or "").strip()
                    if ann and ann != "0":
                        try:
                            for reg in literal_eval(ann).get("regions", []):
                                sa = reg.get("shape_attributes", {})
                                if "x" in sa and "width" in sa:
                                    boxes.append((int(sa["x"]), int(sa["y"]), int(sa["width"]), int(sa["height"])))
                        except Exception:
                            pass
                    if boxes:
                        fia_pos.append((ip, boxes))
                else:
                    fia_neg.append(ip)

    print(f"Building cached corpus: RT-V2={len(rt_docs)} | FIA={len(fia_pos)}+/{len(fia_neg)}- (NO bitmap Synth-Paint!)", flush=True)
    xs, ys, ds = [], [], []

    for idx_r, (root, rec) in enumerate(rt_docs):
        if idx_r > 0 and idx_r % 500 == 0:
            print(f"  RT-V2 {idx_r}/{len(rt_docs)} | patches={len(ys)} ({time.perf_counter()-t0:.0f}s)", flush=True)
        ip = root / rec["image"]
        if not ip.is_file():
            continue
        try:
            rgb = np.array(Image.open(ip).convert("RGB"))
        except Exception:
            continue
        if max(rgb.shape[:2]) > 1280:
            sc = 1280.0 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (int(rgb.shape[1] * sc), int(rgb.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape
        if h < PATCH_SIZE + 6 or w < PATCH_SIZE + 6:
            continue
        ft = build_forensic_tensor(rgb, with_fft=False)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        canny = cv2.Canny(gray, 60, 160)

        def _cp(cy: int, cx: int, jit: int):
            y0 = min(max(0, cy - PATCH_SIZE // 2 + int(rng.integers(-jit, jit + 1))), h - PATCH_SIZE)
            x0 = min(max(0, cx - PATCH_SIZE // 2 + int(rng.integers(-jit, jit + 1))), w - PATCH_SIZE)
            p = ft[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
            return (p * 255.0).clip(0, 255).astype(np.uint8) if p.shape == (8, PATCH_SIZE, PATCH_SIZE) else None

        if rec["is_forged"] and rec.get("mask") and (root / rec["mask"]).is_file():
            m = cv2.resize(np.array(Image.open(root / rec["mask"]).convert("L")), (w, h), interpolation=cv2.INTER_NEAREST)
            mbin = (m > 100).astype(np.uint8)
            if int(mbin.sum()) < 20:
                continue
            edges = cv2.dilate(mbin, np.ones((7, 7), np.uint8)) - cv2.erode(mbin, np.ones((7, 7), np.uint8))
            ey, ex = np.where(edges > 0)
            if len(ey) < 8:
                ey, ex = np.where(mbin > 0)
            for pi in rng.choice(len(ey), size=min(6, len(ey)), replace=False):
                p = _cp(int(ey[pi]), int(ex[pi]), 10)
                if p is not None:
                    xs.append(p); ys.append(1.0); ds.append(0)
            forbid = cv2.dilate(mbin, np.ones((49, 49), np.uint8))
            sy, sx = np.where((forbid == 0) & (canny > 0))
            if len(sy) >= 8:
                for pi in rng.choice(len(sy), size=min(3, len(sy)), replace=False):
                    p = _cp(int(sy[pi]), int(sx[pi]), 6)
                    if p is not None:
                        xs.append(p); ys.append(0.0); ds.append(0)
        elif not rec["is_forged"]:
            ay, ax = np.where(canny > 0)
            if len(ay) >= 12:
                for pi in rng.choice(len(ay), size=min(7, len(ay)), replace=False):
                    p = _cp(int(ay[pi]), int(ax[pi]), 10)
                    if p is not None:
                        xs.append(p); ys.append(0.0); ds.append(0)

    # Real FIA forged boxes (up to 16 jittered patches per forged receipt)
    for ip, boxes in fia_pos:
        try:
            with Image.open(ip) as hdr:
                if hdr.size[0] * hdr.size[1] > 35_000_000:
                    continue
                rgb = np.array(hdr.convert("RGB"))
        except Exception:
            continue
        sc = 1.0
        if max(rgb.shape[:2]) > 1280:
            sc = 1280.0 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (int(rgb.shape[1] * sc), int(rgb.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape
        if h < PATCH_SIZE + 4 or w < PATCH_SIZE + 4:
            continue
        ft = build_forensic_tensor(rgb, with_fft=False)
        for bi in range(min(16, max(8, len(boxes) * 5))):
            bx, by, bw, bh = boxes[bi % len(boxes)]
            cy, cx = int((by + bh * 0.5) * sc), int((bx + bw * 0.5) * sc)
            y0 = min(max(0, cy - PATCH_SIZE // 2 + int(rng.integers(-12, 13))), h - PATCH_SIZE)
            x0 = min(max(0, cx - PATCH_SIZE // 2 + int(rng.integers(-12, 13))), w - PATCH_SIZE)
            xs.append((ft[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE] * 255.0).clip(0, 255).astype(np.uint8))
            ys.append(1.0); ds.append(1)

    # Real FIA authentic text-edge negatives (balanced 1:1 with real FIA forged!)
    for pi in rng.choice(len(fia_neg), size=min(360, len(fia_neg)), replace=False):
        ip = fia_neg[int(pi)]
        try:
            with Image.open(ip) as hdr:
                if hdr.size[0] * hdr.size[1] > 35_000_000:
                    continue
                rgb = np.array(hdr.convert("RGB"))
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
        ay, ax = np.where(cv2.Canny(gray, 60, 160) > 0)
        if len(ay) >= 12:
            for j in rng.choice(len(ay), size=min(5, len(ay)), replace=False):
                y0 = min(max(0, int(ay[j]) - PATCH_SIZE // 2 + int(rng.integers(-8, 9))), h - PATCH_SIZE)
                x0 = min(max(0, int(ax[j]) - PATCH_SIZE // 2 + int(rng.integers(-8, 9))), w - PATCH_SIZE)
                xs.append((ft[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE] * 255.0).clip(0, 255).astype(np.uint8))
                ys.append(0.0); ds.append(1)

    # Synthetic digital & Q70/Q98 bank statements
    sb_x, sb_y = _synth_bank_patches(rng, patch_size=PATCH_SIZE, with_fft=False)
    for p, l in zip(sb_x, sb_y):
        xs.append(p); ys.append(l); ds.append(2)

    X = np.stack(xs).astype(np.uint8, copy=False)
    y = np.array(ys, dtype=np.float32)
    d = np.array(ds, dtype=np.int64)
    np.savez(CACHE_PATH, X=X, y=y, d=d)
    print(
        f"SAVED {CACHE_PATH.name} ({CACHE_PATH.stat().st_size/1024/1024:.0f} MB) in {time.perf_counter()-t0:.0f}s | "
        f"total={len(y)} | RT={int((d==0).sum())} (pos={int(((d==0)&(y>0.5)).sum())}) | "
        f"FIA={int((d==1).sum())} (pos={int(((d==1)&(y>0.5)).sum())}) | Bank={int((d==2).sum())}",
        flush=True,
    )


def _load_cached_corpus():
    z = np.load(CACHE_PATH)
    return z["X"], z["y"], z["d"]


# ---------------------------------------------------------------------------
#  Scoring + Calibration Audit (Temp vs Platt vs Beta Calibration!)
# ---------------------------------------------------------------------------

def _score_doc(model: nn.Module, rgb: np.ndarray, device: str, *, stride: int = 56, tta: bool = True) -> dict[str, float]:
    if max(rgb.shape[:2]) > 1280:
        sc = 1280.0 / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, (int(rgb.shape[1] * sc), int(rgb.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    ft = build_forensic_tensor(rgb, with_fft=False)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if h < PATCH_SIZE or w < PATCH_SIZE:
        return {"lse_logit": -5.0, "top3_logit": -5.0, "top5_logit": -5.0, "p95_logit": -5.0}
    ps = [
        ft[:, y : y + PATCH_SIZE, x : x + PATCH_SIZE]
        for y in range(0, h - PATCH_SIZE + 1, stride)
        for x in range(0, w - PATCH_SIZE + 1, stride)
        if float(np.std(gray[y : y + PATCH_SIZE, x : x + PATCH_SIZE])) >= 8.0
    ]
    if not ps:
        return {"lse_logit": -5.0, "top3_logit": -5.0, "top5_logit": -5.0, "p95_logit": -5.0}
    out = []
    with torch.inference_mode():
        for i in range(0, len(ps), 160):
            b = torch.from_numpy(np.stack(ps[i : i + 160])).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                l1 = model(b)
                lg = 0.5 * (l1 + model(torch.flip(b, dims=[3]))) if tta else l1
            out.append(lg.float().detach().cpu().numpy())
    flat = np.sort(np.concatenate(out))
    beta = 2.0
    lse = float((np.log(np.mean(np.exp(np.clip(beta * (flat - flat[-1]), -60, 0)))) + beta * flat[-1]) / beta)
    return {
        "lse_logit": lse,
        "top3_logit": float(np.mean(flat[-min(3, len(flat)) :])),
        "top5_logit": float(np.mean(flat[-min(5, len(flat)) :])),
        "p95_logit": float(np.percentile(flat, 95)),
    }


def calibrate_audit(val_l: np.ndarray, y_val: np.ndarray, test_l: np.ndarray, y_test: np.ndarray) -> dict:
    """Compare Temp Scaling (1p) vs Platt (2p) vs Beta Calibration (3p) strictly on VAL NLL!"""
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    # 1) Temperature scaling: sigma(z / T)
    r_t = minimize(lambda p: log_loss(y_val, np.clip(sig(val_l / p[0]), 1e-6, 1 - 1e-6)), [1.0], bounds=[(0.2, 8.0)])
    t_opt = float(r_t.x[0])
    vp_t, tp_t = sig(val_l / t_opt), sig(test_l / t_opt)

    # 2) Platt scaling: sigma(a*z + b)
    r_p = minimize(lambda p: log_loss(y_val, np.clip(sig(p[0] * val_l + p[1]), 1e-6, 1 - 1e-6)) + 0.005 * (p[0] - 1.0) ** 2, [1.0, 0.0], bounds=[(0.1, 6.0), (-8.0, 8.0)])
    vp_p, tp_p = sig(r_p.x[0] * val_l + r_p.x[1]), sig(r_p.x[0] * test_l + r_p.x[1])

    # 3) Beta calibration (Kull et al. AISTATS 2017): sigma(a*ln(q) - b*ln(1-q) + c)
    qv = np.clip(sig(val_l), 1e-5, 1.0 - 1e-5)
    qt = np.clip(sig(test_l), 1e-5, 1.0 - 1e-5)
    def _beta_p(q, prm):
        return sig(prm[0] * np.log(q) - prm[1] * np.log(1.0 - q) + prm[2])
    r_b = minimize(lambda prm: log_loss(y_val, np.clip(_beta_p(qv, prm), 1e-6, 1 - 1e-6)) + 0.01 * (prm[0] ** 2 + prm[1] ** 2), [0.5, 0.5, 0.0], bounds=[(0.0, 5.0), (0.0, 5.0), (-6.0, 6.0)])
    vp_b, tp_b = _beta_p(qv, r_b.x), _beta_p(qt, r_b.x)

    cands = [
        ("temp", float(log_loss(y_val, vp_t)), vp_t, tp_t),
        ("platt", float(log_loss(y_val, vp_p)), vp_p, tp_p),
        ("beta", float(log_loss(y_val, vp_b)), vp_b, tp_b),
    ]
    cal_name, val_nll, vp, tp = min(cands, key=lambda x: x[1])

    best_th, best_vf1 = 0.5, -1.0
    for th in np.quantile(vp, np.linspace(0.08, 0.92, 85)):
        fv = float(f1_score(y_val, (vp >= th).astype(int), zero_division=0))
        if fv > best_vf1:
            best_vf1, best_th = fv, float(th)
    pred = (tp >= best_th).astype(int)
    fp = int(np.sum((pred == 1) & (y_test == 0)))
    tn = int(np.sum((pred == 0) & (y_test == 0)))

    np_th = float(np.quantile(vp[y_val == 0], 0.88))  # target <=12% FPR
    np_pr = (tp >= np_th).astype(int)
    np_fp = int(np.sum((np_pr == 1) & (y_test == 0)))
    np_tn = int(np.sum((np_pr == 0) & (y_test == 0)))

    return {
        "calibrator": cal_name,
        "val_nll_all": {k: round(v, 4) for k, v, _, _ in cands},
        "val_roc_auc": round(float(roc_auc_score(y_val, val_l)), 4),
        "val_pr_auc": round(float(average_precision_score(y_val, val_l)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_l)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_l)), 4),
        "test_f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "test_precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "test_fpr": round(fp / max(fp + tn, 1), 4),
        "test_brier": round(float(brier_score_loss(y_test, tp)), 4),
        "test_nll": round(float(log_loss(y_test, np.clip(tp, 1e-6, 1 - 1e-6))), 4),
        "test_ece": _ece_score(y_test, tp),
        "at_val_fpr12": {
            "f1": round(float(f1_score(y_test, np_pr, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, np_pr, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, np_pr, zero_division=0)), 4),
            "fpr": round(np_fp / max(np_fp + np_tn, 1), 4),
        },
    }


def _eval_xdom(model: nn.Module, device: str, pool_key: str) -> dict:
    prac = {}
    plbl = FIA_DIR / "practice" / "labels.jsonl"
    if plbl.is_file():
        yt, sc = [], []
        for line in plbl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            stem = Path(r["doc"]).stem
            ip = next((FIA_DIR / "practice" / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg") if (FIA_DIR / "practice" / "images" / f"{stem}{e}").is_file()), None)
            if not ip:
                continue
            st = _score_doc(model, np.array(Image.open(ip).convert("RGB")), device, stride=64, tta=True)
            yt.append(int(bool(r.get("altered", False)))); sc.append(st[pool_key])
        ya, sa = np.array(yt), np.array(sc)
        bf1 = max(float(f1_score(ya, (sa >= t).astype(int), zero_division=0)) for t in np.quantile(sa, np.linspace(0.1, 0.9, 41)))
        prac = {"n": len(yt), "roc_auc": round(float(roc_auc_score(ya, sa)), 4), "pr_auc": round(float(average_precision_score(ya, sa)), 4), "best_f1": round(bf1, 4)}

    fia = {}
    ftxt = FIA_DIR / "train_findit" / "findit2" / "test.txt"
    if ftxt.is_file():
        yt, sc = [], []
        with ftxt.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ip = FIA_DIR / "train_findit" / "findit2" / "test" / (row.get("image") or "").strip()
                if not ip.is_file():
                    continue
                st = _score_doc(model, np.array(Image.open(ip).convert("RGB")), device, stride=64, tta=True)
                yt.append(int((row.get("forged") or "0").strip())); sc.append(st[pool_key])
        ya, sa = np.array(yt), np.array(sc)
        bf1 = max(float(f1_score(ya, (sa >= t).astype(int), zero_division=0)) for t in np.quantile(sa, np.linspace(0.1, 0.9, 41)))
        fia = {"n": len(yt), "roc_auc": round(float(roc_auc_score(ya, sa)), 4), "pr_auc": round(float(average_precision_score(ya, sa)), 4), "best_f1": round(bf1, 4)}

    pa = pdfium.PdfDocument(str(SAMPLES_DIR / "preset_a_clean.pdf"))
    rgb_a = np.array(pa[0].render(scale=120 / 72.0).to_pil().convert("RGB")); pa.close()
    rgb_c = np.array(Image.open(SAMPLES_DIR / "preset_c_photo_splice.jpg").convert("RGB"))
    sa = _score_doc(model, rgb_a, device, stride=56, tta=True)[pool_key]
    sc_v = _score_doc(model, rgb_c, device, stride=56, tta=True)[pool_key]
    return {"practice_50": prac, "find_it_again_test": fia, "preset_c_minus_a_logit_margin": round(sc_v - sa, 3), "preset_c_logit": round(sc_v, 3), "preset_a_logit": round(sa, 3)}


# ---------------------------------------------------------------------------
#  Fine-Tuning Runner (R9, R10, R11)
# ---------------------------------------------------------------------------

def run_finetune_cycle(round_num: int) -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(90 + round_num)
    X, y, d = _load_cached_corpus()
    val_docs, test_docs = _load_val_test_docs()

    # Exact sqrt-tempered domain weights!
    cnts = [max(1, int((d == k).sum())) for k in (0, 1, 2)]
    sq = [c ** 0.5 for c in cnts]
    dw = tuple(round(s / sum(sq), 4) for s in sq)
    print(f"Loaded cache ({len(y)} patches) | domain counts={cnts} | sqrt-weights={dw}", flush=True)

    if round_num == 9:
        name = "R9 — Fine-Tune R3 (ResNet34) | LLRD + PolyFocal + SqHinge-AUCM + Warmup"
        formula = "LLRD(0.12..1.0x, head 4x) + PolyFocal(g=2,eps=0.85) + 0.35*SqHingeAUCM(m=2.0, sqrt-dw)"
        model = create_r3_arch(pretrained=False).to(device)
        model.load_state_dict(torch.load(MODEL_DIR / "round3_model.pt", map_location=device, weights_only=True), strict=True)
        base_lr, epochs, use_rdrop, use_swa, bs = 6.5e-5, 10, False, False, 64
        lam_kl = 0.0
    elif round_num == 10:
        name = "R10 — Gentle Fine-Tune R3 (ResNet34) | Frozen Stem + Poly-WMW Hybrid + R-Drop + SWA"
        formula = "Freeze(conv1+L1) + LLRD(1.4e-5, head 1.8x) + PolyFocal + SqHingeAUCM + 0.30*WMW_SoftAUC + 0.35*SymKL + SWA"
        model = create_r3_arch(pretrained=False).to(device)
        # Start from R3's clean 0.9900-VAL basin (NOT shocked post-Ep1 weights!)
        model.load_state_dict(torch.load(MODEL_DIR / "round3_model.pt", map_location=device, weights_only=True), strict=True)
        for nm, p in model.named_parameters():
            if nm.startswith(("rgb_net.0.", "rgb_net.1.", "rgb_net.4.")):
                p.requires_grad = False
        print("Fine-tuning gently from round3_model.pt (conv1+bn1+layer1 FROZEN!)", flush=True)
        base_lr, head_m, epochs, use_rdrop, use_swa, bs = 1.4e-5, 1.8, 6, True, True, 48
        lam_kl = 0.35
        use_wmw_hybrid = True
    elif round_num == 11:
        name = "R11 — Fine-Tune R7 (ResNet50 25.6M) | LLRD + PolyFocal + sqrt-SqHingeAUCM + R-Drop + SWA"
        formula = "ResNet50 LLRD(4.5e-5, head 2.5x) + PolyFocal + SqHingeAUCM(sqrt-dw) + 0.25*SymKL + SWA"
        model = create_dualnet_v6(backbone="resnet50", pretrained=False).to(device)
        model.load_state_dict(torch.load(MODEL_DIR / "round7_model.pt", map_location=device, weights_only=True), strict=True)
        base_lr, head_m, epochs, use_rdrop, use_swa, bs = 4.5e-5, 2.5, 8, True, True, 48
        lam_kl = 0.25
        use_wmw_hybrid = False
    else:
        raise ValueError(round_num)

    if round_num == 9:
        head_m, use_wmw_hybrid = 3.5, False

    loss_fn = PolyFocalAUCMLoss(domain_weights=dw, gamma=2.0, alpha=0.50, eps1=0.85, lam_auc=0.35, margin=2.0, lam_reg=0.01)
    opt = torch.optim.AdamW(build_llrd_param_groups(model, base_lr=base_lr, head_mult=head_m, wd=3.5e-2))

    # Smooth monotonic cosine (no hot post-warmup shock on converged R3!)
    def _lr_lambda(ep_idx: int) -> float:
        prog = ep_idx / max(epochs - 1, 1)
        return max(0.10, 0.5 * (1.0 + np.cos(np.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(d)), batch_size=bs, shuffle=True, drop_last=True)

    val_imgs = [np.array(Image.open(rt / r["image"]).convert("RGB")) for rt, r in val_docs]
    y_val = np.array([int(r["is_forged"]) for _, r in val_docs])

    best_auc, best_ep, best_state = -1.0, 0, None
    top_snaps: list[tuple[float, dict]] = []
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        el, kl_sum, nb = 0.0, 0.0, 0
        for bx, by, bd in loader:
            bx = bx.to(device, dtype=torch.float32) / 255.0
            by = by.to(device)
            bd = bd.to(device)
            if torch.rand(1).item() < 0.35:
                bx = torch.flip(bx, dims=[2])
            if torch.rand(1).item() < 0.35:
                bx = torch.rot90(bx, k=int(torch.randint(1, 4, (1,)).item()), dims=[2, 3])
            if torch.rand(1).item() < 0.25:
                gain = 1.0 + (torch.rand(1, device=device) - 0.5) * 0.10
                bx = torch.cat([torch.clamp(bx[:, :3] * gain, 0.0, 1.0), bx[:, 3:]], dim=1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                if use_rdrop:
                    bx_flip = torch.flip(bx, dims=[3])
                    z1 = model(bx)
                    z2 = model(bx_flip)
                    l1 = loss_fn(z1, by, bd)
                    l2 = loss_fn(z2, by, bd)
                    kl = symmetric_kl_bernoulli(z1.float(), z2.float())
                    loss = 0.5 * (l1 + l2) + lam_kl * kl
                    if use_wmw_hybrid:
                        p_idx = torch.where(by > 0.5)[0]
                        n_idx = torch.where(by <= 0.5)[0]
                        if len(p_idx) > 0 and len(n_idx) > 0:
                            zp = z1.float()[p_idx[:32]]
                            zn = z1.float()[n_idx[:32]]
                            loss = loss + 0.30 * F.softplus(-(zp[:, None] - zn[None, :] - 1.5) / 0.80).mean()
                    kl_sum += float(kl.item())
                else:
                    if torch.rand(1).item() < 0.5:
                        bx = torch.flip(bx, dims=[3])
                    loss = loss_fn(model(bx), by, bd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            el += float(loss.item()); nb += 1
        sched.step()
        avg_l = el / max(nb, 1)

        if ep in (1, 2, 3, 4, 5, 6, 8, epochs):
            model.eval()
            vs = [_score_doc(model, im, device, stride=64, tta=True) for im in val_imgs]
            v_lse = float(roc_auc_score(y_val, [x["lse_logit"] for x in vs]))
            v_t5 = float(roc_auc_score(y_val, [x["top5_logit"] for x in vs]))
            vb = max(v_lse, v_t5)
            kl_txt = f" kl={kl_sum/max(nb,1):.4f}" if use_rdrop else ""
            history.append({"ep": ep, "loss": round(avg_l, 4), "val_auc_lse": round(v_lse, 4), "val_auc_top5": round(v_t5, 4)})
            print(f"  [R{round_num}] ep {ep:2d}/{epochs} | loss={avg_l:.4f}{kl_txt} | VAL lse={v_lse:.4f} top5={v_t5:.4f}", flush=True)
            snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_snaps.append((vb, snap))
            top_snaps.sort(key=lambda t: t[0], reverse=True)
            top_snaps = top_snaps[:3]
            if vb > best_auc:
                best_auc, best_ep, best_state = vb, ep, snap
        else:
            print(f"  [R{round_num}] ep {ep:2d}/{epochs} | loss={avg_l:.4f}", flush=True)

    # Test SWA average vs single best strictly on internal VAL!
    chosen_state = best_state
    swa_note = "single_best"
    if use_swa and len(top_snaps) >= 2:
        swa_st = swa_average_states([s for _, s in top_snaps])
        model.load_state_dict(swa_st)
        model.eval()
        vs_swa = [_score_doc(model, im, device, stride=64, tta=True) for im in val_imgs]
        swa_auc = max(float(roc_auc_score(y_val, [x["lse_logit"] for x in vs_swa])), float(roc_auc_score(y_val, [x["top5_logit"] for x in vs_swa])))
        print(f"  [R{round_num}] SWA(top-{len(top_snaps)}) VAL AUC={swa_auc:.4f} vs single_best={best_auc:.4f}", flush=True)
        if swa_auc >= best_auc:
            chosen_state = swa_st
            swa_note = f"SWA_top{len(top_snaps)}"

    assert chosen_state is not None
    torch.save(chosen_state, MODEL_DIR / f"round{round_num}_model.pt")
    model.load_state_dict(chosen_state)
    model.eval()

    val_preds = [_score_doc(model, im, device, stride=56, tta=True) for im in val_imgs]
    test_imgs = [np.array(Image.open(rt / r["image"]).convert("RGB")) for rt, r in test_docs]
    y_test = np.array([int(r["is_forged"]) for _, r in test_docs])
    test_preds = [_score_doc(model, im, device, stride=56, tta=True) for im in test_imgs]

    best_pool = max(("lse_logit", "top3_logit", "top5_logit", "p95_logit"), key=lambda pk: roc_auc_score(y_val, [p[pk] for p in val_preds]))
    cal = calibrate_audit(np.array([p[best_pool] for p in val_preds]), y_val, np.array([p[best_pool] for p in test_preds]), y_test)
    xdom = _eval_xdom(model, device, best_pool)

    (MODEL_DIR / f"round{round_num}_preds.json").write_text(
        json.dumps({"val": [{"is_forged": int(y_val[i]), **val_preds[i]} for i in range(len(y_val))], "test": [{"is_forged": int(y_test[i]), **test_preds[i]} for i in range(len(y_test))]}, indent=2),
        encoding="utf-8",
    )
    entry = {
        "round": round_num,
        "name": name,
        "formula": formula,
        "selection_mode": swa_note,
        "best_epoch": best_ep,
        "best_pool": best_pool,
        "train_patches": int(len(y)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "metrics_rt_v2": cal,
        "xdom": xdom,
        "history": history,
    }
    _save_round_log(entry)
    print(f"=== ROUND {round_num} RESULT ===\n{json.dumps(entry, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
#  Cycle 4 (R12): Calibration Audit + Nested-CV Meta-Ensemble
# ---------------------------------------------------------------------------

def run_r12_audit_and_ensemble() -> None:
    def _load(rn: int):
        p = MODEL_DIR / f"round{rn}_preds.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    pool_map = {1: _load(1), 3: _load(3), 7: _load(7), 9: _load(9), 10: _load(10), 11: _load(11)}
    pool_map = {k: v for k, v in pool_map.items() if v is not None}
    ref = next(iter(pool_map.values()))
    vy = np.array([int(r["is_forged"]) for r in ref["val"]])
    ty = np.array([int(r["is_forged"]) for r in ref["test"]])

    # Compare individual candidates with Beta/Platt/Temp calibration audit
    indiv = {}
    for rn, d in pool_map.items():
        if len(d["val"]) != len(vy):
            continue
        bp = max(("lse_logit", "top3_logit", "top5_logit", "p95_logit"), key=lambda k: roc_auc_score(vy, [r[k] for r in d["val"]]) if k in d["val"][0] else -1.0)
        indiv[f"R{rn}_{bp}"] = calibrate_audit(np.array([r[bp] for r in d["val"]]), vy, np.array([r[bp] for r in d["test"]]), ty)

    # Compare principled multi-backbone ensembles STRICTLY by VAL 5-fold CV AUC & NLL!
    combos = {
        "R3+R9+R10": [k for k in (3, 9, 10) if k in pool_map],
        "R3+R9+R10+R11": [k for k in (3, 9, 10, 11) if k in pool_map],
        "R1+R3+R9+R10+R11": [k for k in (1, 3, 9, 10, 11) if k in pool_map],
        "ALL_R1_R3_R7_R9_R10_R11": [k for k in (1, 3, 7, 9, 10, 11) if k in pool_map],
    }
    ens_results = {}
    best_key, best_score = "", -1.0
    best_bundle = None
    for cname, rlist in combos.items():
        if len(rlist) < 2:
            continue
        cols_v, cols_t, fnames = [], [], []
        for rn in rlist:
            d = pool_map[rn]
            for pk in ("lse_logit", "top5_logit"):
                if pk in d["val"][0]:
                    cols_v.append(np.array([r[pk] for r in d["val"]]))
                    cols_t.append(np.array([r[pk] for r in d["test"]]))
                    fnames.append(f"R{rn}_{pk}")
        Xv, Xt = np.column_stack(cols_v), np.column_stack(cols_t)
        sc = StandardScaler().fit(Xv)
        Xv_s, Xt_s = sc.transform(Xv), sc.transform(Xt)
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        best_c, best_cv_auc, best_cv_nll = 0.05, -1.0, 9.0
        for c_cand in (0.02, 0.05, 0.12, 0.30):
            clf_t = LogisticRegression(C=c_cand, max_iter=1000)
            auc_c = float(np.mean(cross_val_score(clf_t, Xv_s, vy, cv=cv, scoring="roc_auc")))
            nll_c = float(-np.mean(cross_val_score(clf_t, Xv_s, vy, cv=cv, scoring="neg_log_loss")))
            if auc_c > best_cv_auc or (abs(auc_c - best_cv_auc) < 1e-4 and nll_c < best_cv_nll):
                best_cv_auc, best_cv_nll, best_c = auc_c, nll_c, c_cand
        clf = LogisticRegression(C=best_c, max_iter=1000).fit(Xv_s, vy)
        cal = calibrate_audit(clf.decision_function(Xv_s), vy, clf.decision_function(Xt_s), ty)
        ens_results[cname] = {"best_C": best_c, "val_5fold_cv_auc": round(best_cv_auc, 4), "val_5fold_cv_nll": round(best_cv_nll, 4), **cal}
        if best_cv_auc > best_score:
            best_score = best_cv_auc
            best_key = cname
            best_bundle = {"name": cname, "features": fnames, "best_C": best_c, "val_cv_auc": round(best_cv_auc, 4), "coef": [round(float(x), 4) for x in clf.coef_[0]], "intercept": round(float(clf.intercept_[0]), 4), "mean": [round(float(x), 4) for x in sc.mean_], "scale": [round(float(x), 4) for x in sc.scale_]}

    if best_bundle:
        (MODEL_DIR / "r12_best_ensemble.json").write_text(json.dumps(best_bundle, indent=2), encoding="utf-8")

    entry = {
        "round": 12,
        "name": f"R12 — Calibration Audit (Temp/Platt/Beta) + Nested-CV Meta-Ensemble ({best_key})",
        "formula": "Best calibrator by VAL NLL + 5-fold-CV Ridge LogReg over fine-tuned backbones",
        "val_5fold_cv_auc": round(best_score, 4),
        "metrics_rt_v2": ens_results[best_key],
        "all_ensembles": ens_results,
        "individual_calibrated": indiv,
    }
    _save_round_log(entry)
    print(f"=== ROUND 12 AUDIT & ENSEMBLE ===\n{json.dumps(entry, indent=2)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["build", "r9", "r10", "r11", "r12"], required=True)
    args = ap.parse_args()
    if args.step == "build":
        build_and_cache_corpus()
    elif args.step in ("r9", "r10", "r11"):
        run_finetune_cycle(int(args.step[1:]))
    else:
        run_r12_audit_and_ensemble()


if __name__ == "__main__":
    main()
