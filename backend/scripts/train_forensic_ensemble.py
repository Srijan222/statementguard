"""Train complementary Global Document Forgery Net + Calibrated Physics/Neural Meta-Ensemble.

PhD-grade multi-granularity forensic stacking (strict zero-leakage!):
  - Uses the EXACT SAME 3-way split produced by ``train_forensic_dualnet_v4.py``:
      * Train (~501 disjoint RealText-V2 docs)
      * Internal Val (``dualnet_v4_val_split.json``, 87 docs) -> checkpoint & ensemble weights
      * Frozen Held-Out Test (``heldout_test_split.json``, 46 docs) -> touched ONCE!
  - Adds **two orthogonal forensic signals** beyond local 64x64 patches:
      1. **Global Full-Page Model** (``EfficientNet-B0`` & ``ConvNeXt-Tiny``, 5-ch ``RGB+ELA+SRM`` @ 384x384):
         sees whole-page typography, lighting, layout consistency, and AIGC cues!
      2. **12 Classical Physics Features** (zero VRAM): multi-percentile ELA Q90, SRM 5x5,
         multi-Q JPEG Ghost spread (Q62..96), and **8x8 DCT block-grid boundary ratio**.
  - Evaluates **every individual model + val-fit meta-ensemble** honestly on the
    46 frozen unseen RealText-V2 docs, saving ``forensic_ensemble_metrics.json`` and
    the winning Global checkpoint.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from app.pipeline.forensic_cnn import _create_model as create_cnn_v3, compute_ela_plane
from app.pipeline.l2_forensics_plus import extract_srm_channels
from scripts.train_forensic_cnn_realtext import _score_document as score_v3_doc

BACKEND_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = BACKEND_DIR / "benchmarks"
RT_BAL = BENCH_DIR / "realtext_v2_balanced"
RT_500 = BENCH_DIR / "realtext_v2_train500"
MODEL_DIR = BACKEND_DIR / "models"
GLOBAL_SIZE = 384


def _resolve_root(name: str) -> Path:
    return RT_BAL if name == "realtext_v2_balanced" else RT_500


def _compute_physics_features(rgb_u8: np.ndarray) -> np.ndarray:
    """Compute 12 classical document-forensics physics features (zero VRAM)."""
    h, w, _ = rgb_u8.shape
    if max(h, w) > 1024:
        sc = 1024.0 / max(h, w)
        rgb_u8 = cv2.resize(rgb_u8, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)

    # 1. ELA Q90 stats
    ela = compute_ela_plane(rgb_u8, 90) * 20.0
    es = cv2.GaussianBlur(ela, (17, 17), 0)
    e_med = float(np.median(es))
    e_mad = max(float(np.median(np.abs(es - e_med))) * 1.4826, 0.20)
    e_p95 = float(np.percentile(es, 95))
    e_p99 = float(np.percentile(es, 99))
    e_p995 = float(np.percentile(es, 99.5))
    e_z = (e_p995 - e_med) / e_mad
    e_std = max(float(np.std(es)), 1e-4)
    e_skew = float(np.mean(((es - np.mean(es)) / e_std) ** 3))

    # 2. SRM 5x5 noise residual stats
    srm = np.mean(extract_srm_channels(rgb_u8), axis=-1)
    ss = cv2.GaussianBlur(srm, (15, 15), 0)
    s_med = float(np.median(ss))
    s_mad = max(float(np.median(np.abs(ss - s_med))) * 1.4826, 1e-4)
    s_p99 = float(np.percentile(ss, 99))
    s_z = (float(np.percentile(ss, 99.5)) - s_med) / s_mad

    # 3. Multi-Q JPEG Ghost spread (Q62, 76, 90, 96)
    pil = Image.fromarray(rgb_u8, mode="RGB")
    f_rgb = rgb_u8.astype(np.float32)
    g_diffs = []
    for q in (62, 76, 90, 96):
        b = io.BytesIO()
        pil.save(b, format="JPEG", quality=q, subsampling=0)
        b.seek(0)
        rec = np.array(Image.open(b).convert("RGB"), dtype=np.float32)
        g_diffs.append(cv2.GaussianBlur(np.mean(np.abs(f_rgb - rec), axis=2), (15, 15), 0))
    gs = np.max(np.stack(g_diffs, axis=0), axis=0) - np.min(np.stack(g_diffs, axis=0), axis=0)
    g_p99 = float(np.percentile(gs, 99))
    g_std = float(np.std(gs))

    # 4. 8x8 DCT block-grid boundary gradient ratio (JPEG double-compression artifact)
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    bx_mask = (np.arange(gx.shape[1]) % 8) == 7
    by_mask = (np.arange(gy.shape[0]) % 8) == 7
    b_e = (float(np.mean(gx[:, bx_mask])) + float(np.mean(gy[by_mask, :]))) * 0.5
    i_e = (float(np.mean(gx[:, ~bx_mask])) + float(np.mean(gy[~by_mask, :]))) * 0.5
    dct_ratio = b_e / max(i_e, 1e-4)

    return np.array([e_med, e_p95, e_p99, e_p995, e_z, e_skew, s_med, s_p99, s_z, g_p99, g_std, dct_ratio], dtype=np.float32)


def _build_global_5ch(rgb_u8: np.ndarray, size: int = GLOBAL_SIZE) -> np.ndarray:
    """Compute ELA & SRM at native resolution FIRST (preserving DCT grid!), then resize to 384x384."""
    h, w, _ = rgb_u8.shape
    if max(h, w) > 1280:
        sc = 1280.0 / max(h, w)
        rgb_u8 = cv2.resize(rgb_u8, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    ela = compute_ela_plane(rgb_u8, 90)
    srm = np.mean(extract_srm_channels(rgb_u8), axis=-1)
    rgb_r = cv2.resize(rgb_u8, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    ela_r = cv2.resize(ela, (size, size), interpolation=cv2.INTER_AREA)[..., None]
    srm_r = cv2.resize(srm, (size, size), interpolation=cv2.INTER_AREA)[..., None]
    hwc = np.concatenate([rgb_r, ela_r, srm_r], axis=-1)
    return np.transpose(hwc, (2, 0, 1)).astype(np.float32)


def _create_global_net(arch: str = "efficientnet_b0") -> nn.Module:
    from torchvision.models import ConvNeXt_Tiny_Weights, EfficientNet_B0_Weights, convnext_tiny, efficientnet_b0

    class GlobalDocNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if arch == "convnext_tiny":
                base = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
                feat_dim = base.classifier[2].in_features
                base.classifier = nn.Identity()
            else:
                base = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
                feat_dim = base.classifier[1].in_features
                base.classifier = nn.Identity()
            self.backbone = base
            # Adapter mapping 5ch [RGB+ELA+SRM] -> 3ch normalized ImageNet space + freq encoder!
            self.freq_branch = nn.Sequential(
                nn.Conv2d(2, 16, 3, stride=2, padding=1),
                nn.BatchNorm2d(16),
                nn.GELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.40),
                nn.Linear(feat_dim + 64, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, 1),
            )
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rgb = (x[:, :3] - self.mean) / self.std
            fr = self.backbone(rgb).flatten(1)
            ff = self.freq_branch(x[:, 3:]).flatten(1)
            return self.head(torch.cat([fr, ff], dim=1)).squeeze(-1)

    return GlobalDocNet()


def _train_and_score_global(
    arch: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    device: str,
    epochs: int = 14,
    lr: float = 2.5e-4,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model = _create_global_net(arch).to(device)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1.0)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=24, shuffle=True)

    best_auc, best_ep, best_state = -1.0, 0, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        el = 0.0
        for bx, by in loader:
            bx = bx.to(device)
            if torch.rand(1).item() < 0.5:
                bx = torch.flip(bx, dims=[3])
            by_s = by.to(device) * 0.92 + 0.04
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = loss_fn(model(bx), by_s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            el += float(loss.item()) * len(by)
        sched.step()
        if ep in (3, 5, 7, 9, 11, 13, epochs):
            model.eval()
            vp = _predict_batched(model, X_va, device)
            vauc = float(roc_auc_score(y_va, vp))
            print(f"  [{arch}] ep {ep:2d}/{epochs} | loss={el/len(y_tr):.4f} | VAL ROC-AUC={vauc:.4f}", flush=True)
            if vauc > best_auc:
                best_auc, best_ep = vauc, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    va_probs = _predict_batched(model, X_va, device)
    te_probs = _predict_batched(model, X_te, device)
    return {"arch": arch, "best_epoch": best_ep, "val_auc": round(best_auc, 4), "train_s": round(time.perf_counter() - t0, 1), "state": best_state}, va_probs, te_probs


def _predict_batched(model: nn.Module, X: np.ndarray, device: str, bs: int = 32) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            b = torch.from_numpy(X[i : i + bs]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                lg = model(b)
            out.append(torch.sigmoid(lg.float()).detach().cpu().numpy())
    return np.concatenate(out)


def _metric_row(name: str, y_val: np.ndarray, s_val: np.ndarray, y_test: np.ndarray, s_test: np.ndarray) -> dict:
    # Threshold chosen STRICTLY on internal VAL!
    best_th, best_vf1 = 0.5, -1.0
    for th in np.quantile(s_val, np.linspace(0.10, 0.90, 81)):
        fv = float(f1_score(y_val, (s_val >= th).astype(int), zero_division=0))
        if fv > best_vf1:
            best_vf1, best_th = fv, float(th)
    pred = (s_test >= best_th).astype(int)
    fp = int(np.sum((pred == 1) & (y_test == 0)))
    tn = int(np.sum((pred == 0) & (y_test == 0)))
    out = {
        "method": name,
        "val_roc_auc": round(float(roc_auc_score(y_val, s_val)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, s_test)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, s_test)), 4),
        "test_f1_at_val_th": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "test_precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "test_fpr": round(fp / max(fp + tn, 1), 4),
    }
    if 0.0 <= float(np.min(s_test)) and float(np.max(s_test)) <= 1.0:
        out["test_brier"] = round(float(brier_score_loss(y_test, s_test)), 4)
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    np.random.seed(42)

    val_list = json.loads((MODEL_DIR / "dualnet_v4_val_split.json").read_text(encoding="utf-8"))
    val_ids = {r["sample_id"] for r in val_list}
    heldout = json.loads((RT_BAL / "heldout_test_split.json").read_text(encoding="utf-8"))
    heldout_ids = {r["sample_id"] for r in heldout}
    v4_preds = json.loads((MODEL_DIR / "forensic_dualnet_v4_preds.json").read_text(encoding="utf-8"))

    # Reconstruct exact same train_docs (disjoint from val_ids AND heldout_ids!)
    all_pool: list[tuple[Path, dict]] = []
    for r in [json.loads(l) for l in (RT_BAL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]:
        if r["sample_id"] not in heldout_ids and r["sample_id"] not in val_ids:
            all_pool.append((RT_BAL, r))
    seen = {r["sample_id"] for _, r in all_pool}
    for r in [json.loads(l) for l in (RT_500 / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]:
        if r["sample_id"] not in heldout_ids and r["sample_id"] not in val_ids and r["sample_id"] not in seen:
            all_pool.append((RT_500, r))

    val_docs = [(_resolve_root(r["root"]), r) for r in val_list]
    test_docs = [(RT_BAL, r) for r in heldout]

    print(f"Building Global 5-ch (384x384) + Physics tensors: train={len(all_pool)} val={len(val_docs)} test={len(test_docs)}...", flush=True)
    def _load_set(docs: list[tuple[Path, dict]], with_phys: bool):
        xs, ys, ph = [], [], []
        for root, r in docs:
            rgb = np.array(Image.open(root / r["image"]).convert("RGB"))
            xs.append(_build_global_5ch(rgb))
            ys.append(1.0 if r["is_forged"] else 0.0)
            if with_phys:
                ph.append(_compute_physics_features(rgb))
        return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.float32), (np.stack(ph).astype(np.float32) if with_phys else None)

    X_tr, y_tr, _ = _load_set(all_pool, with_phys=False)
    X_va, y_va, P_va = _load_set(val_docs, with_phys=True)
    X_te, y_te, P_te = _load_set(test_docs, with_phys=True)

    # Also score ForensicCNN v3 on val & test
    m_v3 = create_cnn_v3().to(device)
    m_v3.load_state_dict(torch.load(MODEL_DIR / "forensic_cnn_v3.pt", map_location=device, weights_only=True))
    m_v3.eval()
    v3_va = np.array([score_v3_doc(m_v3, np.array(Image.open(rt / r["image"]).convert("RGB")), device, stride=64) for rt, r in val_docs])
    v3_te = np.array([score_v3_doc(m_v3, np.array(Image.open(rt / r["image"]).convert("RGB")), device, stride=64) for rt, r in test_docs])

    # Train BOTH EfficientNet-B0 AND ConvNeXt-Tiny on RTX 4060 (bf16)!
    res_eff, eff_va, eff_te = _train_and_score_global("efficientnet_b0", X_tr, y_tr, X_va, y_va, X_te, device, epochs=14, lr=3.0e-4)
    res_cnx, cnx_va, cnx_te = _train_and_score_global("convnext_tiny", X_tr, y_tr, X_va, y_va, X_te, device, epochs=12, lr=1.2e-4)

    # Save winner global checkpoint
    best_g = res_cnx if res_cnx["val_auc"] >= res_eff["val_auc"] else res_eff
    torch.save(best_g["state"], MODEL_DIR / "forensic_global_net.pt")
    (MODEL_DIR / "forensic_global_net_meta.json").write_text(
        json.dumps({k: v for k, v in best_g.items() if k != "state"}, indent=2),
        encoding="utf-8",
    )

    def _lg(arr: np.ndarray) -> np.ndarray:
        c = np.clip(arr, 1e-4, 1.0 - 1e-4)
        return np.log(c / (1.0 - c))

    v4_va_top3 = np.array([p["top3"] for p in v4_preds["val"]])
    v4_te_top3 = np.array([p["top3"] for p in v4_preds["test"]])
    v4_va_top5 = np.array([p["top5"] for p in v4_preds["val"]])
    v4_te_top5 = np.array([p["top5"] for p in v4_preds["test"]])
    v4_va_p95 = np.array([p["p95"] for p in v4_preds["val"]])
    v4_te_p95 = np.array([p["p95"] for p in v4_preds["test"]])
    v4_va_max = np.array([p["max"] for p in v4_preds["val"]])
    v4_te_max = np.array([p["max"] for p in v4_preds["test"]])

    # Fit regularized LogisticRegression meta-learners in LOGIT space STRICTLY on internal VAL (87 docs)!
    def _stack(feats_va: np.ndarray, feats_te: np.ndarray, c: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
        sc = StandardScaler().fit(feats_va)
        clf = LogisticRegression(C=c, max_iter=1000).fit(sc.transform(feats_va), y_va.astype(int))
        return clf.predict_proba(sc.transform(feats_va))[:, 1], clf.predict_proba(sc.transform(feats_te))[:, 1]

    F_va_all = np.column_stack([_lg(v4_va_top5), _lg(v4_va_p95), _lg(v4_va_max), _lg(eff_va), _lg(cnx_va), _lg(v3_va), P_va])
    F_te_all = np.column_stack([_lg(v4_te_top5), _lg(v4_te_p95), _lg(v4_te_max), _lg(eff_te), _lg(cnx_te), _lg(v3_te), P_te])
    ens_all_va, ens_all_te = _stack(F_va_all, F_te_all, c=0.25)

    F_va_neu = np.column_stack([_lg(v4_va_top5), _lg(v4_va_p95), _lg(eff_va), _lg(cnx_va), _lg(v3_va)])
    F_te_neu = np.column_stack([_lg(v4_te_top5), _lg(v4_te_p95), _lg(eff_te), _lg(cnx_te), _lg(v3_te)])
    ens_neu_va, ens_neu_te = _stack(F_va_neu, F_te_neu, c=0.40)

    # Also evaluate zero-overfit logit-mean blend of diverse architectures!
    w_va = 0.35 * _lg(v4_va_top5) + 0.35 * _lg(cnx_va if res_cnx["val_auc"] >= res_eff["val_auc"] else eff_va) + 0.30 * _lg(eff_va if res_cnx["val_auc"] >= res_eff["val_auc"] else cnx_va)
    w_te = 0.35 * _lg(v4_te_top5) + 0.35 * _lg(cnx_te if res_cnx["val_auc"] >= res_eff["val_auc"] else eff_te) + 0.30 * _lg(eff_te if res_cnx["val_auc"] >= res_eff["val_auc"] else cnx_te)
    blend_va = 1.0 / (1.0 + np.exp(-w_va))
    blend_te = 1.0 / (1.0 + np.exp(-w_te))

    table = [
        _metric_row("ELA Q90 (99.5p Z)", y_va, P_va[:, 4], y_te, P_te[:, 4]),
        _metric_row("SRM 5x5 (99.5p Z)", y_va, P_va[:, 8], y_te, P_te[:, 8]),
        _metric_row("JPEG Ghost (p99)", y_va, P_va[:, 9], y_te, P_te[:, 9]),
        _metric_row("DCT 8x8 Block Ratio", y_va, P_va[:, 11], y_te, P_te[:, 11]),
        _metric_row("ForensicCNN v3 (patch, 94 real docs)", y_va, v3_va, y_te, v3_te),
        _metric_row("ForensicDualNet v4.1 (top3)", y_va, v4_va_top3, y_te, v4_te_top3),
        _metric_row("ForensicDualNet v4.1 (top5)", y_va, v4_va_top5, y_te, v4_te_top5),
        _metric_row("ForensicDualNet v4.1 (p95)", y_va, v4_va_p95, y_te, v4_te_p95),
        _metric_row("GlobalNet EfficientNet-B0 (5ch 384px)", y_va, eff_va, y_te, eff_te),
        _metric_row("GlobalNet ConvNeXt-Tiny (5ch 384px)", y_va, cnx_va, y_te, cnx_te),
        _metric_row("Logit Blend (DualNet v4.1 + EffNet + ConvNeXt)", y_va, blend_va, y_te, blend_te),
        _metric_row("Stacked Neural Ensemble (val-fit LogReg)", y_va, ens_neu_va, y_te, ens_neu_te),
        _metric_row("Full Physics+Neural Meta-Ensemble (val-fit LogReg)", y_va, ens_all_va, y_te, ens_all_te),
    ]
    out = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "train_docs": len(all_pool),
        "val_docs": len(val_docs),
        "frozen_test_docs": len(test_docs),
        "winner_global_arch": best_g["arch"],
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "results": table,
    }
    (MODEL_DIR / "forensic_ensemble_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
