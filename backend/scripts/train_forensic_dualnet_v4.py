"""Train StatementGuard-ForensicDualNet v4.1 (Pretrained ResNet18 + SRM/ELA + SE-Gate).

PhD-grade anti-shortcut dual-stream document forgery detector (Apache-2.0 code):
  - **Stream A (Semantic / Edge / AI-Inpaint RGB)**: ImageNet-pretrained ``resnet18``
    captures font rendering inconsistencies, blocky redactions, edge halos, and
    AIGC/diffusion texture artifacts across multilingual real-world docs.
  - **Stream B (Physics / Compression Residual)**: 5-channel ``SRM 5x5 + KV + ELA Q90/Q75``
    residual CNN captures JPEG quantization mismatches and sensor-noise discontinuities.
  - **Cross-Stream Fusion + Squeeze-Excitation Gate**: Adaptively weights RGB vs Frequency
    cues per patch.
  - **Anti-Shortcut Patch Sampling** (fixes classic forgery-CNN shortcut learning!):
      1. Forged mask-boundary + interior patches (label=1) from ``black`` docs.
      2. **Same-doc unforged hard negatives** (label=0) far (>=24px) outside dilated mask
         — cancels out scanner, camera, DPI, language & global JPEG quality shortcuts!
      3. **Authentic text-edge hard negatives** (label=0) centered on ink edges in ``white``
         docs — matches edge density of forged text edits.
      4. Hard-negative ReportLab + pypdfium2 multi-template bank-statement patches.
  - **Strict 3-Way Zero-Leakage Split**:
      - Train (~85% of disjoint docs): model optimization.
      - Internal Val (~15% of disjoint docs): **checkpoint selection (best doc ROC-AUC)**
        + operating threshold & ensemble stacking weights.
      - Frozen Held-Out Test (``heldout_test_split.json``, 46 docs): touched ONCE at end!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from app.pipeline.forensic_cnn import PATCH_SIZE, build_8ch_tensor
from scripts.train_forensic_cnn import _render_synthetic_statement_rgb, _sample_hard_patches_from_page

BACKEND_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = BACKEND_DIR / "benchmarks"
RT_BAL = BENCH_DIR / "realtext_v2_balanced"
RT_500 = BENCH_DIR / "realtext_v2_train500"
MODEL_DIR = BACKEND_DIR / "models"
V4_WEIGHTS = MODEL_DIR / "forensic_dualnet_v4.pt"
V4_METRICS = MODEL_DIR / "forensic_dualnet_v4_metrics.json"
V4_PREDS = MODEL_DIR / "forensic_dualnet_v4_preds.json"


def create_dualnet_v4(pretrained: bool = True) -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    class ForensicDualNetV4(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            rn = resnet18(weights=weights)
            # Keep RGB backbone up to avgpool (512-dim); fine-tune end-to-end.
            self.rgb_net = nn.Sequential(*list(rn.children())[:-1])

            # 5-ch SRM + ELA Q90/Q75 high-pass frequency stream (no pretrained RGB bias).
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

            # Squeeze-Excitation style fusion gate over [512 + 192 = 704] features.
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
            freq = x[:, 3:]
            fr = self.rgb_net(rgb).flatten(1)
            ff = self.freq_net(freq).flatten(1)
            fused = torch.cat([fr, ff], dim=1)
            gated = fused * (0.5 + self.se_gate(fused))
            return self.classifier(gated).squeeze(-1)

    return ForensicDualNetV4()


def _crop_patch_8ch(full_8ch: np.ndarray, h: int, w: int, cy: int, cx: int, rng: np.random.Generator, jitter: int = 12) -> np.ndarray | None:
    y0 = min(max(0, cy - PATCH_SIZE // 2 + int(rng.integers(-jitter, jitter + 1))), h - PATCH_SIZE)
    x0 = min(max(0, cx - PATCH_SIZE // 2 + int(rng.integers(-jitter, jitter + 1))), w - PATCH_SIZE)
    p = full_8ch[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
    return p if p.shape == (8, PATCH_SIZE, PATCH_SIZE) else None


def _extract_doc_patches_antishortcut(
    root: Path,
    rec: dict,
    rng: np.random.Generator,
    n_pos: int = 10,
    n_same_doc_neg: int = 5,
    n_auth_neg: int = 10,
) -> tuple[list[np.ndarray], list[float]]:
    ip = root / rec["image"]
    if not ip.is_file():
        return [], []
    rgb = np.array(Image.open(ip).convert("RGB"))
    h, w, _ = rgb.shape
    if max(h, w) > 1280:
        sc = 1280.0 / max(h, w)
        rgb = cv2.resize(rgb, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape
    if h < PATCH_SIZE + 8 or w < PATCH_SIZE + 8:
        return [], []

    # Compute 8-ch ONCE per document (DCT-grid aligned & ~5x faster than per-ROI!)
    full_8ch = build_8ch_tensor(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, 60, 160)

    xs: list[np.ndarray] = []
    ys: list[float] = []

    if rec["is_forged"]:
        mask_ok = False
        if rec.get("mask") and (root / rec["mask"]).is_file():
            mask = np.array(Image.open(root / rec["mask"]).convert("L"))
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mbin = (mask > 100).astype(np.uint8)
            if int(mbin.sum()) >= 20:
                mask_ok = True
                # 1) Forged boundary + interior patches (label=1)
                k7 = np.ones((7, 7), np.uint8)
                edges = cv2.dilate(mbin, k7) - cv2.erode(mbin, k7)
                ey, ex = np.where(edges > 0)
                iy, ix = np.where(mbin > 0)
                n_edge = max(1, int(n_pos * 0.7))
                if len(ey) >= 10:
                    for pi in rng.choice(len(ey), size=min(n_edge, len(ey)), replace=False):
                        p = _crop_patch_8ch(full_8ch, h, w, int(ey[pi]), int(ex[pi]), rng, jitter=12)
                        if p is not None:
                            xs.append(p)
                            ys.append(1.0)
                rem = n_pos - len(ys)
                if rem > 0 and len(iy) >= 10:
                    for pi in rng.choice(len(iy), size=min(rem, len(iy)), replace=False):
                        p = _crop_patch_8ch(full_8ch, h, w, int(iy[pi]), int(ix[pi]), rng, jitter=8)
                        if p is not None:
                            xs.append(p)
                            ys.append(1.0)

                # 2) Same-doc UNFORGED hard negatives (far outside dilated mask, centered on ink edges!)
                if n_same_doc_neg > 0:
                    forbid = cv2.dilate(mbin, np.ones((49, 49), np.uint8))  # >=24px buffer
                    safe_edge_y, safe_edge_x = np.where((forbid == 0) & (canny > 0))
                    if len(safe_edge_y) >= 20:
                        for pi in rng.choice(len(safe_edge_y), size=min(n_same_doc_neg, len(safe_edge_y)), replace=False):
                            p = _crop_patch_8ch(full_8ch, h, w, int(safe_edge_y[pi]), int(safe_edge_x[pi]), rng, jitter=6)
                            if p is not None:
                                xs.append(p)
                                ys.append(0.0)
        if not mask_ok:
            # Skip forged docs lacking valid pixel masks (don't inject label noise!)
            return [], []
    else:
        # 3) Authentic text-edge hard negatives (match edge density of forged boundaries!)
        ay, ax = np.where(canny > 0)
        n_edge_auth = int(n_auth_neg * 0.8)
        if len(ay) >= 20:
            for pi in rng.choice(len(ay), size=min(n_edge_auth, len(ay)), replace=False):
                p = _crop_patch_8ch(full_8ch, h, w, int(ay[pi]), int(ax[pi]), rng, jitter=12)
                if p is not None:
                    xs.append(p)
                    ys.append(0.0)
        tries = 0
        while len(ys) < n_auth_neg and tries < n_auth_neg * 8:
            tries += 1
            y0 = int(rng.integers(0, h - PATCH_SIZE))
            x0 = int(rng.integers(0, w - PATCH_SIZE))
            if float(np.std(gray[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE])) < 9.0:
                continue
            xs.append(full_8ch[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE])
            ys.append(0.0)

    return xs, ys


def score_doc_v4(model: nn.Module, rgb_u8: np.ndarray, device: str, stride: int = 56) -> dict[str, float]:
    """Return multiple pooling statistics (max, top3_mean, top5_mean, p95) for clean stacking."""
    h, w, _ = rgb_u8.shape
    if max(h, w) > 1280:
        sc = 1280.0 / max(h, w)
        rgb_u8 = cv2.resize(rgb_u8, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb_u8.shape
    if h < PATCH_SIZE or w < PATCH_SIZE:
        return {"max": 0.0, "top3": 0.0, "top5": 0.0, "p95": 0.0}
    full_8ch = build_8ch_tensor(rgb_u8)
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    patches = []
    for y in range(0, h - PATCH_SIZE + 1, stride):
        for x in range(0, w - PATCH_SIZE + 1, stride):
            if float(np.std(gray[y : y + PATCH_SIZE, x : x + PATCH_SIZE])) < 8.0:
                continue
            patches.append(full_8ch[:, y : y + PATCH_SIZE, x : x + PATCH_SIZE])
    if not patches:
        return {"max": 0.0, "top3": 0.0, "top5": 0.0, "p95": 0.0}
    ps = []
    with torch.inference_mode():
        for i in range(0, len(patches), 192):
            b = torch.from_numpy(np.stack(patches[i : i + 192])).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(b)
            ps.append(torch.sigmoid(logits.float()).detach().cpu().numpy())
    flat = np.sort(np.concatenate(ps))
    return {
        "max": float(flat[-1]),
        "top3": float(np.mean(flat[-min(3, len(flat)) :])),
        "top5": float(np.mean(flat[-min(5, len(flat)) :])),
        "p95": float(np.percentile(flat, 95)),
    }


def _eval_split(model: nn.Module, docs: list[tuple[Path, dict]], device: str, stride: int = 56) -> tuple[float, float, list[dict]]:
    y_true = np.array([1 if r["is_forged"] else 0 for _, r in docs])
    preds = []
    top3_list = []
    for root, r in docs:
        rgb = np.array(Image.open(root / r["image"]).convert("RGB"))
        st = score_doc_v4(model, rgb, device, stride=stride)
        top3_list.append(st["top3"])
        preds.append({"sample_id": r["sample_id"], "is_forged": bool(r["is_forged"]), "language_code": r.get("language_code", ""), **st})
    arr = np.array(top3_list)
    return float(roc_auc_score(y_true, arr)), float(average_precision_score(y_true, arr)), preds


def main() -> None:
    t0 = time.perf_counter()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(202699)

    heldout = json.loads((RT_BAL / "heldout_test_split.json").read_text(encoding="utf-8"))
    heldout_ids = {r["sample_id"] for r in heldout}
    test_docs = [(RT_BAL, r) for r in heldout]

    # Combine strictly disjoint RealText-V2 train sources
    all_pool: list[tuple[Path, dict]] = []
    for r in [json.loads(l) for l in (RT_BAL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]:
        if r["sample_id"] not in heldout_ids:
            all_pool.append((RT_BAL, r))
    if (RT_500 / "manifest.jsonl").is_file():
        seen = {r["sample_id"] for _, r in all_pool}
        for r in [json.loads(l) for l in (RT_500 / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]:
            if r["sample_id"] not in heldout_ids and r["sample_id"] not in seen:
                all_pool.append((RT_500, r))

    # Stratified 85% / 15% internal Train / Val split (ZERO leakage into heldout!)
    pos_pool = [x for x in all_pool if x[1]["is_forged"]]
    neg_pool = [x for x in all_pool if not x[1]["is_forged"]]
    rng.shuffle(pos_pool)
    rng.shuffle(neg_pool)
    nv_pos = max(12, int(len(pos_pool) * 0.15))
    nv_neg = max(12, int(len(neg_pool) * 0.15))
    val_docs = pos_pool[:nv_pos] + neg_pool[:nv_neg]
    train_docs = pos_pool[nv_pos:] + neg_pool[nv_neg:]

    print(
        f"Zero-leakage 3-way split: train={len(train_docs)} | val={len(val_docs)} | frozen_test={len(test_docs)}",
        flush=True,
    )
    (MODEL_DIR / "dualnet_v4_val_split.json").write_text(
        json.dumps([{"root": p.name, **r} for p, r in val_docs], indent=2),
        encoding="utf-8",
    )

    X_tr, y_tr = [], []
    for root, rec in train_docs:
        px, py = _extract_doc_patches_antishortcut(root, rec, rng, n_pos=12, n_same_doc_neg=6, n_auth_neg=14)
        X_tr.extend(px)
        y_tr.extend(py)
    real_cnt = len(y_tr)

    # Synthetic bank-statement hard negatives + Q-mismatched splices
    bank_styles = [
        ("Helvetica", "#0F172A", "#F8FAFC", "#CBD5E1", 8.5),
        ("Times-Roman", "#14532D", "#F0FDF4", "#BBF7D0", 8.4),
        ("Courier", "#312E81", "#EEF2FF", "#C7D2FE", 7.8),
        ("Helvetica", "#1E293B", "#F1F5F9", "#94A3B8", 8.0),
    ]
    for si, st in enumerate(bank_styles):
        b = _render_synthetic_statement_rgb(600 + si, font_name=st[0], header_hex=st[1], stripe_hex=st[2], border_hex=st[3], font_size=st[4])
        a = _render_synthetic_statement_rgb(700 + si, font_name=st[0], header_hex=st[1], stripe_hex=st[2], border_hex=st[3], font_size=st[4])
        px, py = _sample_hard_patches_from_page(b, a, rng, n_neg=90, n_pos=60)
        X_tr.extend(px)
        y_tr.extend(py)

    X_arr = np.stack(X_tr).astype(np.float32)
    y_arr = np.array(y_tr, dtype=np.float32)
    print(
        f"Patches ready: total={len(y_arr)} (real={real_cnt}, synth_bank={len(y_arr)-real_cnt}, "
        f"pos={int(y_arr.sum())}, neg={int(len(y_arr)-y_arr.sum())})",
        flush=True,
    )

    model = create_dualnet_v4(pretrained=True).to(device)
    params = sum(p.numel() for p in model.parameters())
    pos_w = torch.tensor([(len(y_arr) - y_arr.sum()) / max(y_arr.sum(), 1.0)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    opt = torch.optim.AdamW(
        [
            {"params": model.rgb_net.parameters(), "lr": 1.6e-4},
            {"params": list(model.freq_net.parameters()) + list(model.se_gate.parameters()) + list(model.classifier.parameters()), "lr": 1.0e-3},
        ],
        weight_decay=3e-2,
    )
    epochs = 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr)), batch_size=64, shuffle=True)

    best_val_auc = -1.0
    best_ep = 0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        el = 0.0
        for bx, by in loader:
            bx = bx.to(device)
            if torch.rand(1).item() < 0.5:
                bx = torch.flip(bx, dims=[3])
            if torch.rand(1).item() < 0.25:
                bx = torch.flip(bx, dims=[2])
            # Light Gaussian jitter ONLY on RGB stream keeps SRM/ELA physics honest
            if torch.rand(1).item() < 0.25:
                noise = torch.randn_like(bx[:, :3]) * 0.006
                bx = torch.cat([torch.clamp(bx[:, :3] + noise, 0.0, 1.0), bx[:, 3:]], dim=1)
            by_s = by.to(device) * 0.94 + 0.03
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = loss_fn(model(bx), by_s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            el += float(loss.item()) * len(by)
        sched.step()
        avg = el / len(y_arr)

        if ep in (2, 4, 6, 8, 10, 12, 14, 16):
            model.eval()
            v_auc, v_pr, _ = _eval_split(model, val_docs, device, stride=64)
            history.append({"epoch": ep, "loss": round(avg, 4), "val_auc": round(v_auc, 4), "val_pr_auc": round(v_pr, 4)})
            print(f"  Epoch {ep:2d}/{epochs} | loss={avg:.4f} | VAL ROC-AUC={v_auc:.4f} | VAL PR-AUC={v_pr:.4f}", flush=True)
            if v_auc > best_val_auc:
                best_val_auc = v_auc
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"  Epoch {ep:2d}/{epochs} | loss={avg:.4f}", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, V4_WEIGHTS)

    # Final calibrated eval: pick operating threshold STRICTLY on internal VAL, apply ONCE to frozen TEST!
    model.eval()
    val_auc, val_pr, val_preds = _eval_split(model, val_docs, device, stride=56)
    vy = np.array([1 if p["is_forged"] else 0 for p in val_preds])
    vs = np.array([p["top3"] for p in val_preds])
    val_th, val_f1 = 0.5, 0.0
    for th in np.linspace(0.20, 0.90, 71):
        f1t = float(f1_score(vy, (vs >= th).astype(int), zero_division=0))
        if f1t > val_f1:
            val_f1, val_th = f1t, float(th)

    test_auc, test_pr, test_preds = _eval_split(model, test_docs, device, stride=56)
    ty = np.array([1 if p["is_forged"] else 0 for p in test_preds])
    ts = np.array([p["top3"] for p in test_preds])
    tp_val = (ts >= val_th).astype(int)
    p50 = (ts >= 0.50).astype(int)
    fp_v = int(np.sum((tp_val == 1) & (ty == 0)))
    tn_v = int(np.sum((tp_val == 0) & (ty == 0)))

    metrics = {
        "model": "StatementGuard-ForensicDualNet v4.1 (Pretrained ResNet18 + SRM/ELA + SE-Gate, Anti-Shortcut)",
        "license_note": "Code Apache-2.0; RealText-V2 subset CC-BY-NC-4.0 (eval/research only)",
        "params": params,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "real_train_docs": len(train_docs),
        "real_val_docs": len(val_docs),
        "real_heldout_test_docs": len(test_docs),
        "train_patches": int(len(y_arr)),
        "best_epoch": best_ep,
        "val_roc_auc": round(val_auc, 4),
        "val_pr_auc": round(val_pr, 4),
        "val_selected_threshold": round(val_th, 3),
        "val_f1": round(val_f1, 4),
        "train_seconds": round(time.perf_counter() - t0, 1),
        "heldout_realtext_roc_auc": round(test_auc, 4),
        "heldout_realtext_pr_auc": round(test_pr, 4),
        "at_val_threshold": {
            "threshold": round(val_th, 3),
            "f1": round(float(f1_score(ty, tp_val, zero_division=0)), 4),
            "precision": round(float(precision_score(ty, tp_val, zero_division=0)), 4),
            "recall": round(float(recall_score(ty, tp_val, zero_division=0)), 4),
            "fpr": round(fp_v / max(fp_v + tn_v, 1), 4),
        },
        "at_0_50": {
            "f1": round(float(f1_score(ty, p50, zero_division=0)), 4),
            "precision": round(float(precision_score(ty, p50, zero_division=0)), 4),
            "recall": round(float(recall_score(ty, p50, zero_division=0)), 4),
        },
        "history": history,
    }
    V4_METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    V4_PREDS.write_text(json.dumps({"val": val_preds, "test": test_preds}, indent=2), encoding="utf-8")
    print(f"Saved {V4_WEIGHTS.name} ({V4_WEIGHTS.stat().st_size/1024/1024:.1f} MB)", flush=True)
    print("FINAL v4.1 METRICS (VAL-SELECTED CHECKPOINT & THRESHOLD -> FROZEN TEST):", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
