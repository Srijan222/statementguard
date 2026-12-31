"""R19-R23: 5-Cycle Progressive Mathematical Loss & Optimization Suite (AIForge-Doc-v2.0.2).

CC BY-NC-SA 4.0 research-only suite — leaves default Apache-2.0 StatementGuard models untouched.

Applies ALL 5 mathematical loss upgrades in Cycle 1 (R19) and refines the formula & approach
across 5 strictly controlled, val-selected, zero-leakage cycles (R19 -> R20 -> R21 -> R22 -> R23):
  1. Changed-Pixel Soft Mask Target:  Y_soft = max(clip(||I_f - I_a||_1 / tau, 0, 1), alpha * Y_rect)
  2. Group-DRO + Within-Domain Soft-AUC:  w_d <- w_d * exp(eta * L_d) / Z
  3. JPEG-Invariance Consistency Loss:  SymKL(sigma(z(x)/T), sigma(z(x_q)/T))
  4. One-Sided Smooth pAUC (LogSumExp tail focus on hardest authentic negatives)
  5. Anti-Forgetting Anchor:  L2-SP (||theta - theta_0||^2) + KL Distillation from R14c on RT-V2

Uses a fast disk-backed uint8 mmap cache (r19_cache/) so zero full-res 3508px PNG decodes run
during training (< 60 MB Python RAM, ~2.5 GB VRAM, ~15-30x faster epochs!).
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import time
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
from sklearn.model_selection import StratifiedKFold

from scripts.eval_and_audit_aiforge import (
    AIF_DIR,
    MODEL_DIR,
    OUT_JSON as AIF_EVAL_JSON,
    SPLITS_JSON,
    _eval_bin,
    _pixel_loc_metrics,
    _to_gray3,
    _to_jpeg,
    build_and_audit_splits,
)
from scripts.eval_heavy_benchmarks import _load_tdoc_pos, _tdoc_metrics
from scripts.exp_r13_r14_suite import (
    FIA_DIR,
    ForensicUNetR34,
    SAMPLES_DIR,
    WIN_SIZE,
    _load_val_test_docs,
    _restore_bn_momentum,
    _set_bn_momentum,
    build_10ch_forensic_tensor,
    infer_unet_page,
    lovasz_hinge_loss,
    swa_average_states,
)
from scripts.exp_r14b_unet_fixed import _doc_pool_logit
from scripts.exp_rounds import RT_500, RT_1200, RT_BAL, _save_round_log
from scripts.exp_rounds_6_7 import RT_1500B

CACHE_DIR = AIF_DIR / "r19_cache"
SRC_LIST = ("wildreceipt", "sroie", "cord", "xfund")
SRC_TO_ID = {s: i for i, s in enumerate(SRC_LIST)}
SUITE_JSON = MODEL_DIR / "r19_r23_suite_results.json"


# ---------------------------------------------------------------------------
#  1. Fast Zero-Leakage Paired 384x384 Mmap Cache + Precomputed R14c KD Logits
# ---------------------------------------------------------------------------

def _crop_paired_384(f_rgb: np.ndarray, a_rgb: np.ndarray, m_raw: np.ndarray, bbox: list[int], rng: np.random.Generator):
    h0, w0, _ = f_rgb.shape
    sc = 1.0
    if max(h0, w0) > 1280:
        sc = 1280.0 / max(h0, w0)
        f_rgb = cv2.resize(f_rgb, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
        a_rgb = cv2.resize(a_rgb, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
        m_raw = cv2.resize(m_raw, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_NEAREST)
    h, w, _ = f_rgb.shape
    if h < WIN_SIZE or w < WIN_SIZE:
        ph, pw = max(0, WIN_SIZE - h), max(0, WIN_SIZE - w)
        f_rgb = cv2.copyMakeBorder(f_rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        a_rgb = cv2.copyMakeBorder(a_rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        m_raw = cv2.copyMakeBorder(m_raw, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        h, w, _ = f_rgb.shape

    bx0, by0, bx1, by1 = [int(v * sc) for v in bbox]
    cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
    y0 = min(max(0, cy - WIN_SIZE // 2 + int(rng.integers(-52, 53))), h - WIN_SIZE)
    x0 = min(max(0, cx - WIN_SIZE // 2 + int(rng.integers(-52, 53))), w - WIN_SIZE)
    fc = f_rgb[y0 : y0 + WIN_SIZE, x0 : x0 + WIN_SIZE]
    ac = a_rgb[y0 : y0 + WIN_SIZE, x0 : x0 + WIN_SIZE]
    mc = (m_raw[y0 : y0 + WIN_SIZE, x0 : x0 + WIN_SIZE] > 127).astype(np.uint8) * 255
    # Exact pixel L1 diff map [0..255] inside edit box (masked to rect so JPEG noise outside doesn't pollute)
    diff = np.mean(np.abs(fc.astype(np.float32) - ac.astype(np.float32)), axis=2)
    diff_u8 = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    diff_u8 = np.where(mc > 0, diff_u8, 0).astype(np.uint8)
    return fc, ac, mc, diff_u8


def build_fast_cache(force: bool = False) -> None:
    meta_p = CACHE_DIR / "meta.json"
    if meta_p.is_file() and not force:
        print(f"Cache ready at {CACHE_DIR}: {meta_p.read_text(encoding='utf-8')}", flush=True)
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8")) if SPLITS_JSON.is_file() else build_and_audit_splits()
    tr_recs = splits["train"]
    rng = np.random.default_rng(202619)

    # Stratified cap favoring harder XFUND & CORD so every source has strong coverage (~1,080 pairs total!)
    by_s: dict[str, list[dict]] = {s: [] for s in SRC_LIST}
    for r in tr_recs:
        if r["source_dataset"] in by_s:
            by_s[r["source_dataset"]].append(r)
    quotas = {"xfund": 310, "cord": 320, "wildreceipt": 280, "sroie": 190}
    chosen: list[dict] = []
    for s in SRC_LIST:
        pool = by_s[s]
        pick = rng.choice(len(pool), size=min(quotas[s], len(pool)), replace=False)
        chosen.extend([pool[int(i)] for i in pick])
    rng.shuffle(chosen)
    n = len(chosen)
    print(f"Building fast 384x384 mmap cache for {n} paired AIForge train docs ({ {s: len([x for x in chosen if x['source_dataset']==s]) for s in SRC_LIST} })...", flush=True)

    f_arr = np.lib.format.open_memmap(CACHE_DIR / "forg.npy", mode="w+", dtype=np.uint8, shape=(n, WIN_SIZE, WIN_SIZE, 3))
    a_arr = np.lib.format.open_memmap(CACHE_DIR / "auth.npy", mode="w+", dtype=np.uint8, shape=(n, WIN_SIZE, WIN_SIZE, 3))
    m_arr = np.lib.format.open_memmap(CACHE_DIR / "rect.npy", mode="w+", dtype=np.uint8, shape=(n, WIN_SIZE, WIN_SIZE))
    d_arr = np.lib.format.open_memmap(CACHE_DIR / "diff.npy", mode="w+", dtype=np.uint8, shape=(n, WIN_SIZE, WIN_SIZE))
    s_arr = np.zeros(n, dtype=np.int64)

    for i, rec in enumerate(chosen):
        with Image.open(AIF_DIR / rec["forged"]) as fi, Image.open(AIF_DIR / rec["authentic"]) as ai, Image.open(AIF_DIR / rec["mask"]) as mi:
            fc, ac, mc, dc = _crop_paired_384(
                np.array(fi.convert("RGB")),
                np.array(ai.convert("RGB")),
                np.array(mi.convert("L")),
                rec["bbox_xyxy"],
                rng,
            )
        f_arr[i] = fc
        a_arr[i] = ac
        m_arr[i] = mc
        d_arr[i] = dc
        s_arr[i] = SRC_TO_ID[rec["source_dataset"]]
        if (i + 1) % 250 == 0 or (i + 1) == n:
            print(f"  cached {i+1}/{n} pairs ({time.perf_counter()-t0:.1f}s)", flush=True)
            gc.collect()
    f_arr.flush(); a_arr.flush(); m_arr.flush(); d_arr.flush()
    del f_arr, a_arr, m_arr, d_arr
    np.save(CACHE_DIR / "src.npy", s_arr)

    # Cache 140 RT-V2 train crops + precomputed R14c reference pooled logits for fast KD!
    val_docs, test_docs = _load_val_test_docs()
    excl = {r["sample_id"] for _, r in val_docs} | {r["sample_id"] for _, r in test_docs}
    seen = set(excl)
    rt_pool = []
    for root in (RT_BAL, RT_500, RT_1200, RT_1500B):
        mp = root / "manifest.jsonl"
        if not mp.is_file():
            continue
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["sample_id"] not in seen:
                seen.add(r["sample_id"])
                rt_pool.append((root / r["image"], (root / r["mask"]) if r.get("mask") else None, bool(r["is_forged"])))
    rt_pos = [x for x in rt_pool if x[2] and x[1] is not None and x[1].is_file()]
    rt_neg = [x for x in rt_pool if not x[2]]
    rt_pick = [rt_pos[int(i)] for i in rng.choice(len(rt_pos), size=min(70, len(rt_pos)), replace=False)] + [
        rt_neg[int(i)] for i in rng.choice(len(rt_neg), size=min(70, len(rt_neg)), replace=False)
    ]
    nr = len(rt_pick)
    r_arr = np.zeros((nr, WIN_SIZE, WIN_SIZE, 3), dtype=np.uint8)
    rm_arr = np.zeros((nr, WIN_SIZE, WIN_SIZE), dtype=np.uint8)
    ry_arr = np.zeros(nr, dtype=np.float32)
    for i, (ip, mp, is_f) in enumerate(rt_pick):
        with Image.open(ip) as im:
            rgb = np.array(im.convert("RGB"))
        h0, w0, _ = rgb.shape
        sc = min(1.0, 1280.0 / max(h0, w0))
        if sc < 1.0:
            rgb = cv2.resize(rgb, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
        mk = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)
        if is_f and mp is not None:
            with Image.open(mp) as mm:
                mk = (cv2.resize(np.array(mm.convert("L")), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 100).astype(np.uint8) * 255
        if rgb.shape[0] < WIN_SIZE or rgb.shape[1] < WIN_SIZE:
            ph, pw = max(0, WIN_SIZE - rgb.shape[0]), max(0, WIN_SIZE - rgb.shape[1])
            rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            mk = cv2.copyMakeBorder(mk, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        h, w, _ = rgb.shape
        if is_f and mk.max() > 0:
            ys, xs = np.where(mk > 0)
            k = int(rng.integers(0, len(ys)))
            y0 = min(max(0, int(ys[k]) - WIN_SIZE // 2), h - WIN_SIZE)
            x0 = min(max(0, int(xs[k]) - WIN_SIZE // 2), w - WIN_SIZE)
        else:
            y0 = int(rng.integers(0, h - WIN_SIZE + 1))
            x0 = int(rng.integers(0, w - WIN_SIZE + 1))
        r_arr[i] = rgb[y0 : y0 + WIN_SIZE, x0 : x0 + WIN_SIZE]
        rm_arr[i] = mk[y0 : y0 + WIN_SIZE, x0 : x0 + WIN_SIZE]
        ry_arr[i] = 1.0 if (is_f and rm_arr[i].sum() > 0) else 0.0

    # Precompute R14c reference doc logits + downsampled masks for instant zero-overhead KD!
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ref_m = ForensicUNetR34(in_freq_ch=7, pretrained=False).to(dev)
    ref_m.load_state_dict(torch.load(MODEL_DIR / "round14c_unet_r34_ft.pt", map_location=dev), strict=True)
    ref_m.eval()
    ref_logits = np.zeros(nr, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, nr, 4):
            tens = np.stack([build_10ch_forensic_tensor(r_arr[j]) for j in range(i, min(nr, i + 4))])
            bx = torch.from_numpy(tens).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                lg, _ = ref_m(bx)
            ref_logits[i : i + len(tens)] = _doc_pool_logit(lg).float().cpu().numpy()
    del ref_m
    if dev == "cuda":
        torch.cuda.empty_cache()

    np.save(CACHE_DIR / "rt_rgb.npy", r_arr)
    np.save(CACHE_DIR / "rt_msk.npy", rm_arr)
    np.save(CACHE_DIR / "rt_y.npy", ry_arr)
    np.save(CACHE_DIR / "rt_ref_logit.npy", ref_logits)

    # Pick stratified 64-pair validation subset (16 each source) for fast, balanced val selection
    va_by_s: dict[str, list[dict]] = {s: [] for s in SRC_LIST}
    for r in splits["val"]:
        if r["source_dataset"] in va_by_s:
            va_by_s[r["source_dataset"]].append(r)
    val_ids = []
    for s in SRC_LIST:
        p = va_by_s[s]
        pick = rng.choice(len(p), size=min(16, len(p)), replace=False)
        val_ids.extend([p[int(i)]["spec_id"] for i in pick])

    meta = {"n_pairs": n, "n_rt": nr, "val64_ids": val_ids, "elapsed_s": round(time.perf_counter() - t0, 1)}
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Cache built cleanly in {meta['elapsed_s']}s! (n_pairs={n}, n_rt={nr}, val64={len(val_ids)})", flush=True)


# ---------------------------------------------------------------------------
#  2. Shared Math Building Blocks (All 5 Upgrades + R20-R22 Refinements)
# ---------------------------------------------------------------------------

def _sym_kl(z1: torch.Tensor, z2: torch.Tensor, temp: float = 1.5) -> torch.Tensor:
    p1 = torch.sigmoid(z1.float() / temp).clamp(1e-5, 1.0 - 1e-5)
    p2 = torch.sigmoid(z2.float() / temp).clamp(1e-5, 1.0 - 1e-5)
    kl12 = p1 * torch.log(p1 / p2) + (1.0 - p1) * torch.log((1.0 - p1) / (1.0 - p2))
    kl21 = p2 * torch.log(p2 / p1) + (1.0 - p2) * torch.log((1.0 - p2) / (1.0 - p1))
    return 0.5 * (kl12 + kl21).mean()


def _soft_target(rect_t: torch.Tensor, diff_t: torch.Tensor, alpha_rect: float = 0.25, tau: float = 12.0) -> torch.Tensor:
    """Changed-pixel soft target: preserves full 1.0 on real edited pixels, softens unchanged rect pixels."""
    # diff_t is uint8-scaled diff * 4 / 255 -> raw L1 ~ diff_t * (255/4)
    raw_l1 = diff_t.float() * 63.75
    d_norm = (raw_l1 / tau).clamp(0.0, 1.0)
    return torch.maximum(d_norm, rect_t.float() * alpha_rect)


def _l2sp_penalty(model: nn.Module, ref_params: dict[str, torch.Tensor], lam_enc: float, lam_dec: float) -> torch.Tensor:
    enc_acc = torch.zeros((), device=next(model.parameters()).device)
    dec_acc = torch.zeros_like(enc_acc)
    for name, p in model.named_parameters():
        if not p.requires_grad or name not in ref_params:
            continue
        diff2 = (p - ref_params[name]).pow(2).sum()
        if name.startswith(("stem.", "enc1.", "enc2.", "enc3.", "enc4.")):
            enc_acc = enc_acc + diff2
        else:
            dec_acc = dec_acc + diff2
    return lam_enc * enc_acc + lam_dec * dec_acc


def _group_dro_smooth_pauc(
    z_doc: torch.Tensor,
    yi: torch.Tensor,
    src_ids: torch.Tensor,
    group_w: np.ndarray,
    *,
    margin: float = 1.6,
    tau_pauc: float = 1.1,
    per_src_losses: dict[int, float] | None = None,
) -> torch.Tensor:
    """Within-domain one-sided smooth LogSumExp pAUC weighted by Group-DRO weights."""
    tot = z_doc.sum() * 0.0
    w_sum = 0.0
    for sid in range(len(SRC_LIST)):
        m = src_ids == sid
        if not m.any():
            continue
        zs, ys = z_doc[m], yi[m]
        pos = zs[ys > 0.5]
        neg = zs[ys <= 0.5]
        if len(pos) > 0 and len(neg) > 0:
            mat = (margin - (pos[:, None] - neg[None, :])) / tau_pauc
            lse = (torch.logsumexp(mat, dim=1) - float(np.log(len(neg)))) * tau_pauc
            l_s = F.softplus(lse).mean()
            w = float(group_w[sid])
            tot = tot + w * l_s
            w_sum += w
            if per_src_losses is not None:
                per_src_losses[sid] = float(l_s.detach().item())
    return (tot / w_sum) if w_sum > 0 else (z_doc.sum() * 0.0)


def _in_crop_contrastive_loss(feat: torch.Tensor, mask: torch.Tensor, yi: torch.Tensor, margin: float = 0.35) -> torch.Tensor:
    """Pull forged interior d0 pixel embeddings away from each crop's OWN unedited background mean!"""
    fm = F.normalize(feat.float(), dim=1)  # [B, C, Hf, Wf]
    ym = F.interpolate(mask.float(), size=fm.shape[2:], mode="nearest").squeeze(1)  # [B, Hf, Wf]
    losses = []
    for b in range(fm.shape[0]):
        if yi[b].item() < 0.5:
            continue
        pos_m = ym[b] > 0.5
        neg_m = ym[b] <= 0.1
        if int(pos_m.sum()) < 4 or int(neg_m.sum()) < 16:
            continue
        f_b = fm[b].permute(1, 2, 0)  # [H, W, C]
        mu_p = F.normalize(f_b[pos_m].mean(dim=0, keepdim=True), dim=1)
        mu_n = F.normalize(f_b[neg_m].mean(dim=0, keepdim=True), dim=1)
        cos_sim = (mu_p * mu_n).sum()
        # Push forged prototype away from same-doc background prototype!
        losses.append(F.relu(cos_sim - (1.0 - margin)).pow(2))
    return torch.stack(losses).mean() if losses else (feat.sum() * 0.0)


def _augment_pair_view(rgb_u8: np.ndarray, mode: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (clean_or_gray_rgb, degraded_rgb) for JPEG/blur consistency loss."""
    base = _to_gray3(rgb_u8) if rng.random() < 0.50 else rgb_u8
    if mode == "jpeg_blur":
        q = int(rng.integers(65, 93))
        deg = _to_jpeg(base, q=q)
        if rng.random() < 0.40:
            sig = float(rng.uniform(0.3, 0.8))
            deg = cv2.GaussianBlur(deg, (3, 3), sigmaX=sig)
    else:
        q = int(rng.integers(72, 93))
        deg = _to_jpeg(base, q=q)
    return base, deg


def _build_batch_tensors(
    f_mm, a_mm, m_mm, d_mm, s_arr,
    pair_indices: list[int],
    rng: np.random.Generator,
    *,
    aug_mode: str = "jpeg",
    flip_consistency: bool = False,
):
    x1_l, x2_l, mr_l, md_l, y_l, s_l = [], [], [], [], [], []
    for idx in pair_indices:
        sid = int(s_arr[idx])
        for is_f in (1, 0):
            rgb = np.array(f_mm[idx] if is_f else a_mm[idx])
            mr = np.array(m_mm[idx] if is_f else np.zeros((WIN_SIZE, WIN_SIZE), dtype=np.uint8))
            dm = np.array(d_mm[idx] if is_f else np.zeros((WIN_SIZE, WIN_SIZE), dtype=np.uint8))
            hf = bool(rng.random() < 0.5)
            vf = bool(rng.random() < 0.3)
            if hf:
                rgb, mr, dm = np.ascontiguousarray(rgb[:, ::-1]), np.ascontiguousarray(mr[:, ::-1]), np.ascontiguousarray(dm[:, ::-1])
            if vf:
                rgb, mr, dm = np.ascontiguousarray(rgb[::-1, :]), np.ascontiguousarray(mr[::-1, :]), np.ascontiguousarray(dm[::-1, :])
            v1, v2 = _augment_pair_view(rgb, aug_mode, rng)
            if flip_consistency:
                v2 = np.ascontiguousarray(v2[:, ::-1])  # flipped view (aligned back in logit space!)
            x1_l.append(build_10ch_forensic_tensor(v1))
            x2_l.append(build_10ch_forensic_tensor(v2))
            mr_l.append((mr[None].astype(np.float32) / 255.0))
            md_l.append((dm[None].astype(np.float32) / 255.0))
            y_l.append(1.0 if (is_f and mr.sum() > 0) else 0.0)
            s_l.append(sid)
    return (
        torch.from_numpy(np.stack(x1_l)),
        torch.from_numpy(np.stack(x2_l)),
        torch.from_numpy(np.stack(mr_l)),
        torch.from_numpy(np.stack(md_l)),
        torch.tensor(y_l, dtype=torch.float32),
        torch.tensor(s_l, dtype=torch.long),
    )


def _eval_fast_all(model: nn.Module, val_recs: list[dict], rt_val_docs: list, dev: str, views=("rgb", "gray", "q85")) -> dict:
    out: dict = {}
    for vw in views:
        yt, sc, by_s = [], [], {s: ([], []) for s in SRC_LIST}
        pix_aucs, hits = [], []
        for rec in val_recs:
            s_name = rec["source_dataset"]
            for is_f, key in ((0, "authentic"), (1, "forged")):
                with Image.open(AIF_DIR / rec[key]) as im:
                    rgb = np.array(im.convert("RGB"))
                if vw == "gray":
                    rgb = _to_gray3(rgb)
                elif vw == "q85":
                    rgb = _to_jpeg(rgb, q=85)
                val, pm = infer_unet_page(model, rgb, dev)
                yt.append(is_f); sc.append(float(val))
                if s_name in by_s:
                    by_s[s_name][0].append(is_f); by_s[s_name][1].append(float(val))
                if is_f == 1:
                    a, h1, _ = _pixel_loc_metrics(pm, AIF_DIR / rec["mask"])
                    pix_aucs.append(a); hits.append(h1)
        ev = _eval_bin(yt, sc)
        # Also compute FPR at Recall >= 90% (key underwriting operating point!)
        yt_a, sc_a = np.array(yt), np.array(sc)
        fpr_90 = 1.0
        for thr in np.sort(np.unique(sc_a)):
            pr = (sc_a >= thr).astype(int)
            if float(recall_score(yt_a, pr, zero_division=0)) >= 0.90:
                fp = int(np.sum((pr == 1) & (yt_a == 0)))
                tn = int(np.sum((pr == 0) & (yt_a == 0)))
                fpr_90 = min(fpr_90, fp / max(fp + tn, 1))
        ev["fpr_at_rec90"] = round(float(fpr_90), 4)
        ev["auth_med"] = round(float(np.median(sc_a[yt_a == 0])), 4)
        ev["forg_med"] = round(float(np.median(sc_a[yt_a == 1])), 4)
        ev["by_source"] = {s: round(float(roc_auc_score(ys, ss)), 4) for s, (ys, ss) in by_s.items() if len(set(ys)) == 2}
        if pix_aucs:
            ev["pix_mean"] = round(float(np.mean(pix_aucs)), 4)
            ev["top1pct"] = round(float(np.mean(hits)), 4)
        out[vw] = ev
        out[f"{vw}_y"] = yt
        out[f"{vw}_scores"] = [round(x, 5) for x in sc]

    if rt_val_docs:
        yr, sr = [], []
        for root, r in rt_val_docs:
            with Image.open(root / r["image"]) as im:
                s, _ = infer_unet_page(model, np.array(im.convert("RGB")), dev)
            yr.append(1 if r["is_forged"] else 0); sr.append(s)
        out["rt_v2"] = _eval_bin(yr, sr)
        out["rt_v2_scores"] = [round(x, 5) for x in sr]
        out["rt_v2_y"] = yr
    return out


def _eval_full_cycle(model: nn.Module, te_recs: list[dict], rt_te_docs: list, dev: str) -> dict:
    res = _eval_fast_all(model, te_recs, rt_te_docs, dev, views=("rgb", "gray", "q85"))
    # Strip big arrays into separate preds dump at caller
    da = pdfium.PdfDocument(str(SAMPLES_DIR / "preset_a_clean.pdf"))
    rgb_a = np.array(da[0].render(scale=150 / 72.0).to_pil().convert("RGB")); da.close()
    rgb_c = np.array(Image.open(SAMPLES_DIR / "preset_c_photo_splice.jpg").convert("RGB"))
    sa, _ = infer_unet_page(model, rgb_a, dev)
    sc_v, _ = infer_unet_page(model, rgb_c, dev)
    res["preset_a"] = round(sa, 4)
    res["preset_c"] = round(sc_v, 4)
    res["preset_c_minus_a"] = round(sc_v - sa, 4)
    return res


# ---------------------------------------------------------------------------
#  3. Cycle Runner (R19 -> R20 -> R21 -> R22)
# ---------------------------------------------------------------------------

def run_cycle(cid: int, epochs: int = 4, steps_per_ep: int = 120) -> dict:
    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    f_mm = np.load(CACHE_DIR / "forg.npy", mmap_mode="r")
    a_mm = np.load(CACHE_DIR / "auth.npy", mmap_mode="r")
    m_mm = np.load(CACHE_DIR / "rect.npy", mmap_mode="r")
    d_mm = np.load(CACHE_DIR / "diff.npy", mmap_mode="r")
    s_arr = np.load(CACHE_DIR / "src.npy")
    rt_rgb = np.load(CACHE_DIR / "rt_rgb.npy")
    rt_y = np.load(CACHE_DIR / "rt_y.npy")
    rt_ref_lg = np.load(CACHE_DIR / "rt_ref_logit.npy")

    val_set = set(meta["val64_ids"])
    val_recs = [r for r in splits["val"] if r["spec_id"] in val_set]
    te_set = set(splits["test_fast_ids"])
    te_recs = [r for r in splits["test"] if r["spec_id"] in te_set]
    rt_val_all, rt_te_docs = _load_val_test_docs()
    rt_v_pos = [x for x in rt_val_all if x[1]["is_forged"]][:20]
    rt_v_neg = [x for x in rt_val_all if not x[1]["is_forged"]][:20]
    rt_val_sub = rt_v_pos + rt_v_neg

    # Cycle-specific configuration & mathematically evolving formula!
    # Tuned directly from R19 underfitting diagnosis (loss stuck at 1.15, L2-SP too stiff, too few steps!).
    cfgs = {
        19: {
            "name": "R19 (Cycle 1) — All 5 Formulas: SoftMask + GroupDRO(0.08) + JPEG SymKL + Smooth pAUC + L2-SP KD",
            "init": "round14c_unet_r34_ft.pt",
            "tau_soft": 12.0, "alpha_rect": 0.25, "dro_eta": 0.08, "balanced_src": False,
            "edge_mode": "morph", "aug_mode": "jpeg", "lam_cons": 0.35, "temp_cons": 1.5,
            "tau_pauc": 1.10, "margin_pauc": 1.6, "lam_sp_enc": 2e-4, "lam_sp_dec": 2e-4, "lam_kd": 0.35,
            "lam_ctx": 0.0, "use_asam": False, "flip_cons": False, "poly_eps": 0.0,
            "enc_lr": 3.5e-5, "dec_lr": 1.4e-4, "tversky_a": 0.5, "tversky_b": 0.5, "pw": 3.5,
        },
        20: {
            "name": "R20 (Cycle 2) — Balanced Source + GroupDRO(0.22) + Sobel-Soft(pw=5,a=0.45) + 10x looser L2-SP + Q65-92+Blur",
            "init": "round14c_unet_r34_ft.pt",
            "tau_soft": 8.0, "alpha_rect": 0.45, "dro_eta": 0.22, "balanced_src": True,
            "edge_mode": "sobel", "aug_mode": "jpeg_blur", "lam_cons": 0.35, "temp_cons": 1.4,
            "tau_pauc": 0.95, "margin_pauc": 1.9, "lam_sp_enc": 3e-5, "lam_sp_dec": 1e-5, "lam_kd": 0.18,
            "lam_ctx": 0.0, "use_asam": False, "flip_cons": False, "poly_eps": 0.0,
            "enc_lr": 5.5e-5, "dec_lr": 2.2e-4, "tversky_a": 0.45, "tversky_b": 0.55, "pw": 5.0,
        },
        21: {
            "name": "R21 (Cycle 3) — Bounded DRO([0.15..0.38]) + In-Crop Cosine Contrastive (d0) + No-Blur JPEG + Stronger KD",
            "init": "round14c_unet_r34_ft.pt",
            "tau_soft": 8.0, "alpha_rect": 0.50, "dro_eta": 0.18, "balanced_src": True,
            "edge_mode": "sobel", "aug_mode": "jpeg", "lam_cons": 0.30, "temp_cons": 1.4,
            "tau_pauc": 0.90, "margin_pauc": 2.0, "lam_sp_enc": 4e-5, "lam_sp_dec": 1e-5, "lam_kd": 0.30,
            "lam_ctx": 0.25, "use_asam": False, "flip_cons": False, "poly_eps": 0.0,
            "enc_lr": 5.0e-5, "dec_lr": 2.2e-4, "tversky_a": 0.50, "tversky_b": 0.50, "pw": 5.0,
        },
        22: {
            "name": "R22 (Cycle 4) — Bounded DRO + BN-Safe ASAM(0.015) + Poly1-SoftEdge + R-Drop HFlip+JPEG+Blur + pAUC(0.75) + SWA",
            "init": "round14c_unet_r34_ft.pt",
            "tau_soft": 7.5, "alpha_rect": 0.48, "dro_eta": 0.16, "balanced_src": True,
            "edge_mode": "sobel", "aug_mode": "jpeg_blur", "lam_cons": 0.35, "temp_cons": 1.3,
            "tau_pauc": 0.75, "margin_pauc": 2.2, "lam_sp_enc": 4e-5, "lam_sp_dec": 1e-5, "lam_kd": 0.32,
            "lam_ctx": 0.22, "use_asam": True, "flip_cons": True, "poly_eps": 0.65,
            "enc_lr": 4.8e-5, "dec_lr": 2.0e-4, "tversky_a": 0.55, "tversky_b": 0.45, "pw": 5.0,
        },
    }
    cfg = cfgs[cid]
    print(f"\n=== {cfg['name']} ===", flush=True)

    model = ForensicUNetR34(in_freq_ch=7, pretrained=False).to(dev)
    init_sd = torch.load(MODEL_DIR / cfg["init"], map_location=dev)
    model.load_state_dict(init_sd, strict=True)
    # Frozen parameter snapshot for L2-SP anti-forgetting!
    ref_params = {k: v.detach().to(dev).clone() for k, v in model.named_parameters()}

    # Hook decoder d0 features for R21/R22 in-crop pixel contrastive loss
    feat_holder: dict[str, torch.Tensor] = {}
    hook = None
    if cfg["lam_ctx"] > 0:
        hook = model.dec0.register_forward_hook(lambda m, inp, out: feat_holder.__setitem__("d0", out))

    enc_p, dec_p = [], []
    for name, p in model.named_parameters():
        (enc_p if name.startswith(("stem.", "enc1.", "enc2.", "enc3.", "enc4.")) else dec_p).append(p)
    # Weight decay set to 0 because L2-SP replaces pulling toward zero!
    opt = torch.optim.AdamW([{"params": enc_p, "lr": cfg["enc_lr"]}, {"params": dec_p, "lr": cfg["dec_lr"]}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

    rng = np.random.default_rng(202600 + cid)
    idx_by_src = [np.where(s_arr == sid)[0] for sid in range(len(SRC_LIST))]
    group_w = np.ones(len(SRC_LIST), dtype=np.float64) / len(SRC_LIST)
    rt_n = len(rt_rgb)

    best_sel = -1.0
    best_state = None
    swa_pool: list[tuple[float, dict]] = []
    hist = []

    def _compute_step_loss(x1, x2, mr, md, yi, si, rt_x, rt_ry, rt_rl, per_src_acc):
        z1, aux1 = model(x1)
        f_d0 = feat_holder.get("d0")
        z2, _ = model(x2)
        if cfg["flip_cons"]:
            z2 = torch.flip(z2, dims=[3])

        y_soft = _soft_target(mr, md, alpha_rect=cfg["alpha_rect"], tau=cfg["tau_soft"])
        zf = z1.float()
        pw = torch.tensor(float(cfg.get("pw", 3.5)), device=zf.device)

        # Edge weighting (morphological gradient + optional Sobel gradient of changed pixels!)
        dil = F.max_pool2d(y_soft, 5, 1, 2)
        ero = -F.max_pool2d(-y_soft, 5, 1, 2)
        edge = (dil - ero).clamp(0.0, 1.0)
        if cfg["edge_mode"] == "sobel":
            gx = (y_soft[:, :, :, 2:] - y_soft[:, :, :, :-2]).abs()
            gy = (y_soft[:, :, 2:, :] - y_soft[:, :, :-2, :]).abs()
            sob = F.pad(gx, (1, 1, 0, 0)) + F.pad(gy, (0, 0, 1, 1))
            w_pix = 1.0 + 3.5 * edge + 2.5 * sob.clamp(0.0, 1.0)
        else:
            w_pix = 1.0 + 3.5 * edge

        bce_map = F.binary_cross_entropy_with_logits(zf, y_soft, pos_weight=pw, reduction="none")
        if cfg["poly_eps"] > 0:
            pt = torch.sigmoid(zf) * y_soft + (1.0 - torch.sigmoid(zf)) * (1.0 - y_soft)
            bce_map = bce_map + cfg["poly_eps"] * (1.0 - pt).clamp(0.0, 1.0) * 0.25
        ebce = (bce_map * w_pix).sum() / w_pix.sum().clamp(min=1.0)

        ya = F.interpolate(y_soft, size=aux1.shape[2:], mode="bilinear", align_corners=False)
        abce = F.binary_cross_entropy_with_logits(aux1.float(), ya, pos_weight=pw)

        # Soft Tversky (continuous soft masks!)
        p = torch.sigmoid(zf)
        tp = (p * y_soft).sum(dim=(1, 2, 3))
        fp = (p * (1.0 - y_soft)).sum(dim=(1, 2, 3))
        fn = ((1.0 - p) * y_soft).sum(dim=(1, 2, 3))
        has_p = (mr.sum(dim=(1, 2, 3)) > 0).float()
        tv = 1.0 - (tp + 1.0) / (tp + cfg["tversky_a"] * fp + cfg["tversky_b"] * fn + 1.0)
        tv_l = (tv * has_p).sum() / has_p.sum().clamp(min=1.0)

        # Doc-level BCE + Group-DRO within-domain smooth pAUC!
        z1_doc = _doc_pool_logit(z1)
        z2_doc = _doc_pool_logit(z2)
        img_bce = 0.5 * (F.binary_cross_entropy_with_logits(z1_doc, yi) + F.binary_cross_entropy_with_logits(z2_doc, yi))
        pauc_l = _group_dro_smooth_pauc(
            0.5 * (z1_doc + z2_doc), yi, si, group_w,
            margin=cfg["margin_pauc"], tau_pauc=cfg["tau_pauc"], per_src_losses=per_src_acc,
        )

        # JPEG / Blur / HFlip Consistency SymKL (map + doc logit)
        cons_l = _sym_kl(z1, z2, temp=cfg["temp_cons"]) + 0.5 * _sym_kl(z1_doc, z2_doc, temp=cfg["temp_cons"])

        # Auxiliary in-crop pixel contrastive loss (R21/R22)
        ctx_l = _in_crop_contrastive_loss(f_d0, mr, yi) if (cfg["lam_ctx"] > 0 and f_d0 is not None) else zf.sum() * 0.0

        # Anti-forgetting RT-V2 KL Distillation + L2-SP parameter anchor!
        z_rt, _ = model(rt_x)
        zr_doc = _doc_pool_logit(z_rt)
        kd_l = _sym_kl(zr_doc, rt_rl, temp=2.0) + 0.35 * F.binary_cross_entropy_with_logits(zr_doc, rt_ry)
        sp_l = _l2sp_penalty(model, ref_params, cfg["lam_sp_enc"], cfg["lam_sp_dec"])

        total = (
            0.38 * ebce + 0.12 * abce + 0.25 * tv_l
            + 0.28 * img_bce + 0.35 * pauc_l
            + cfg["lam_cons"] * cons_l
            + cfg["lam_ctx"] * ctx_l
            + cfg["lam_kd"] * kd_l
            + sp_l
        )
        return total

    for ep in range(1, epochs + 1):
        model.train()
        tot_l = 0.0
        src_ema = np.zeros(len(SRC_LIST), dtype=np.float64)
        src_cnt = np.zeros(len(SRC_LIST), dtype=np.float64)

        for step in range(1, steps_per_ep + 1):
            # Pick 2 pairs -> 4 images (forged+auth x 2 views inside loss) per step (lean ~2.5 GB VRAM!)
            if cfg["balanced_src"]:
                s_pair = [int((step * 2 + k) % len(SRC_LIST)) for k in (0, 1)]
                p_idxs = [int(rng.choice(idx_by_src[sp])) for sp in s_pair]
            else:
                p_idxs = [int(i) for i in rng.integers(0, len(s_arr), size=2)]

            x1, x2, mr, md, yi, si = _build_batch_tensors(
                f_mm, a_mm, m_mm, d_mm, s_arr, p_idxs, rng,
                aug_mode=cfg["aug_mode"], flip_consistency=cfg["flip_cons"],
            )
            x1, x2, mr, md, yi, si = x1.to(dev), x2.to(dev), mr.to(dev), md.to(dev), yi.to(dev), si.to(dev)

            # 2 RT-V2 retention crops for KD (1 pos + 1 neg)
            r_idx = [int(rng.integers(0, rt_n // 2)), int(rng.integers(rt_n // 2, rt_n))]
            rt_x = torch.from_numpy(np.stack([build_10ch_forensic_tensor(rt_rgb[j]) for j in r_idx])).to(dev)
            rt_ry = torch.from_numpy(rt_y[r_idx]).to(dev)
            rt_rl = torch.from_numpy(rt_ref_lg[r_idx]).to(dev)

            per_src_acc: dict[int, float] = {}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                loss = _compute_step_loss(x1, x2, mr, md, yi, si, rt_x, rt_ry, rt_rl, per_src_acc)
            loss.backward()

            if cfg["use_asam"]:
                # BN-safe ASAM ascent (Foret et al., ICLR 2021 §3)
                saved_bn = _set_bn_momentum(model, False)
                eps_dict: dict[str, torch.Tensor] = {}
                with torch.no_grad():
                    norm_sq = torch.zeros((), device=dev)
                    for name, p in model.named_parameters():
                        if p.grad is None:
                            continue
                        w_sc = p.detach().abs() + 1e-4
                        norm_sq = norm_sq + (w_sc * p.grad).pow(2).sum()
                    gnorm = torch.sqrt(norm_sq + 1e-12)
                    scale = 0.015 / gnorm
                    for name, p in model.named_parameters():
                        if p.grad is None:
                            continue
                        e_w = (p.detach().abs() + 1e-4).pow(2) * p.grad * scale
                        p.add_(e_w)
                        eps_dict[name] = e_w
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    loss2 = _compute_step_loss(x1, x2, mr, md, yi, si, rt_x, rt_ry, rt_rl, {})
                loss2.backward()
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if name in eps_dict:
                            p.sub_(eps_dict[name])
                eps_dict.clear()
                _restore_bn_momentum(model, saved_bn)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_l += float(loss.item())
            for sid, lv in per_src_acc.items():
                src_ema[sid] += lv
                src_cnt[sid] += 1.0
            if step % 50 == 0:
                print(f"    R{cid} ep{ep} step {step}/{steps_per_ep} loss={tot_l/step:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)

        sched.step()
        # Update Group-DRO weights dynamically, bounded to [0.15, 0.38] so saturated XFUND never starves other sources!
        for sid in range(len(SRC_LIST)):
            if src_cnt[sid] > 0:
                group_w[sid] *= float(np.exp(cfg["dro_eta"] * (src_ema[sid] / src_cnt[sid])))
        group_w /= group_w.sum()
        group_w = np.clip(group_w, 0.15, 0.38)
        group_w /= group_w.sum()

        # Run expensive full-res val sweep at mid-point & final epoch (fast & clean!)
        should_eval = (ep == epochs) or (ep == max(2, epochs // 2)) or (epochs <= 3)
        if not should_eval:
            print(f"  [R{cid} ep {ep}/{epochs}] loss={tot_l/steps_per_ep:.4f} | w={[round(float(x),2) for x in group_w]} ({time.perf_counter()-t0:.0f}s)", flush=True)
            continue

        # Fast balanced val check (rgb + gray + q85 + RT-V2!)
        ev_v = _eval_fast_all(model, val_recs, rt_val_sub, dev, views=("rgb", "gray", "q85"))
        v_rgb = ev_v["rgb"]["roc_auc"] or 0.0
        v_gry = ev_v["gray"]["roc_auc"] or 0.0
        v_q85 = ev_v["q85"]["roc_auc"] or 0.0
        v_rt = ev_v["rt_v2"]["roc_auc"] or 0.0
        # Balanced multi-objective selection score (strictly val — ZERO test peeking!)
        sel = 0.25 * v_rgb + 0.25 * v_gry + 0.30 * v_q85 + 0.20 * v_rt
        print(
            f"  [R{cid} ep {ep}/{epochs}] loss={tot_l/steps_per_ep:.4f} | val RGB={v_rgb:.4f} GRAY={v_gry:.4f} Q85={v_q85:.4f} RT={v_rt:.4f} "
            f"| sel={sel:.4f} | w={[round(float(x),2) for x in group_w]} ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )
        hist.append({
            "ep": ep, "loss": round(tot_l / steps_per_ep, 4),
            "val_rgb": v_rgb, "val_gray": v_gry, "val_q85": v_q85, "val_rt": v_rt,
            "val_q85_fpr90": ev_v["q85"]["fpr_at_rec90"],
            "val_by_src_rgb": ev_v["rgb"]["by_source"],
            "group_w": [round(float(x), 3) for x in group_w],
            "sel": round(sel, 4),
        })
        st_cpu = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        swa_pool.append((sel, st_cpu))
        if sel > best_sel:
            best_sel = sel
            best_state = st_cpu

    chosen, chosen_tag = best_state, "best_ep"
    if len(swa_pool) >= 2:
        swa_pool.sort(key=lambda x: x[0], reverse=True)
        top_states = [x[1] for x in swa_pool[: min(3, len(swa_pool))]]
        sw = swa_average_states(top_states)
        model.load_state_dict(sw)
        ev_sw = _eval_fast_all(model, val_recs, rt_val_sub, dev, views=("rgb", "gray", "q85"))
        sel_sw = 0.25 * (ev_sw["rgb"]["roc_auc"] or 0.0) + 0.25 * (ev_sw["gray"]["roc_auc"] or 0.0) + 0.30 * (ev_sw["q85"]["roc_auc"] or 0.0) + 0.20 * (ev_sw["rt_v2"]["roc_auc"] or 0.0)
        print(f"  [R{cid}-SWA] val RGB={ev_sw['rgb']['roc_auc']} GRAY={ev_sw['gray']['roc_auc']} Q85={ev_sw['q85']['roc_auc']} RT={ev_sw['rt_v2']['roc_auc']} | sel={sel_sw:.4f}", flush=True)
        if sel_sw >= best_sel:
            chosen, chosen_tag = sw, "SWA"

    if hook is not None:
        hook.remove()

    ckpt_p = MODEL_DIR / f"round{cid}_unet_r34_aiforge.pt"
    torch.save(chosen, ckpt_p)
    model.load_state_dict(chosen)

    # Full blind evaluation on fast150 + RT-V2 TEST 46 + Preset C-A!
    te_ev = _eval_full_cycle(model, te_recs, rt_te_docs, dev)
    va_ev = _eval_fast_all(model, val_recs, rt_val_sub, dev, views=("rgb", "gray", "q85"))

    preds_p = MODEL_DIR / f"round{cid}_preds.json"
    preds_dump = {"val": {}, "test": {}}
    for k in ("rgb_y", "rgb_scores", "gray_y", "gray_scores", "q85_y", "q85_scores", "rt_v2_y", "rt_v2_scores"):
        preds_dump["val"][k] = va_ev.pop(k, [])
        preds_dump["test"][k] = te_ev.pop(k, [])
    preds_p.write_text(json.dumps(preds_dump), encoding="utf-8")

    summary = {
        "round": cid,
        "name": cfg["name"],
        "chosen": chosen_tag,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "val_best_sel": round(max(best_sel, sel_sw if len(swa_pool) >= 2 else -1.0), 4),
        "history": hist,
        "test": te_ev,
    }
    cur = json.loads(SUITE_JSON.read_text(encoding="utf-8")) if SUITE_JSON.is_file() else {}
    cur[f"R{cid}"] = summary
    SUITE_JSON.write_text(json.dumps(cur, indent=2), encoding="utf-8")

    _save_round_log({
        "round": cid, "name": cfg["name"], "formula": json.dumps({k: v for k, v in cfg.items() if k not in ("name", "init")}),
        "backbone": "resnet34-unet", "elapsed_s": summary["elapsed_s"], "history": hist, "metrics": te_ev,
    })
    print(
        f"  [R{cid} FINAL TEST ({chosen_tag})] RGB={te_ev['rgb']['roc_auc']} (FPR90={te_ev['rgb']['fpr_at_rec90']}, pix={te_ev['rgb']['pix_mean']}) | "
        f"GRAY={te_ev['gray']['roc_auc']} | Q85={te_ev['q85']['roc_auc']} (FPR90={te_ev['q85']['fpr_at_rec90']}) | "
        f"RT-V2={te_ev['rt_v2']['roc_auc']} | by_src_rgb={te_ev['rgb']['by_source']} | C-A={te_ev['preset_c_minus_a']:+.4f}",
        flush=True,
    )
    del model, ref_params
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
#  4. Cycle 5 (R23): Strict VAL-Calibrated Multi-Model Ensemble + TDoc Audit
# ---------------------------------------------------------------------------

def _fit_best_calibrator(va_z: np.ndarray, va_y: np.ndarray, te_z: np.ndarray) -> tuple[str, np.ndarray]:
    """Compare Temp, Platt, and Beta calibration strictly by NLL on validation set."""
    def _sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    eps = 1e-6
    best_nll, best_name, best_p = 1e9, "temp", _sig(te_z)

    # Temperature
    r_t = minimize(lambda t: log_loss(va_y, np.clip(_sig(va_z / max(float(t[0]), 0.1)), eps, 1 - eps)), [1.0], bounds=[(0.15, 8.0)])
    p_va = np.clip(_sig(va_z / float(r_t.x[0])), eps, 1 - eps)
    nll = log_loss(va_y, p_va)
    if nll < best_nll:
        best_nll, best_name, best_p = nll, "temp", _sig(te_z / float(r_t.x[0]))

    # Platt
    lr = LogisticRegression(C=10.0)
    lr.fit(va_z[:, None], va_y)
    nll = log_loss(va_y, np.clip(lr.predict_proba(va_z[:, None])[:, 1], eps, 1 - eps))
    if nll < best_nll:
        best_nll, best_name, best_p = nll, "platt", lr.predict_proba(te_z[:, None])[:, 1]

    # Beta (Kull et al., AISTATS 2017)
    pv = np.clip(_sig(va_z), eps, 1 - eps)
    pt = np.clip(_sig(te_z), eps, 1 - eps)
    fv = np.column_stack([np.log(pv), -np.log(1 - pv)])
    ft = np.column_stack([np.log(pt), -np.log(1 - pt)])
    lrb = LogisticRegression(C=5.0)
    lrb.fit(fv, va_y)
    nll = log_loss(va_y, np.clip(lrb.predict_proba(fv)[:, 1], eps, 1 - eps))
    if nll < best_nll:
        best_nll, best_name, best_p = nll, "beta", lrb.predict_proba(ft)[:, 1]
    return best_name, np.clip(best_p, eps, 1 - eps)


def run_cycle_23_ensemble() -> dict:
    print("\n=== R23 (Cycle 5) — Strict VAL-Calibrated Multi-Model Ensemble (R18..R22) + TDoc Audit ===", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    val_set = set(meta["val64_ids"])
    val_recs = [r for r in splits["val"] if r["spec_id"] in val_set]
    te_set = set(splits["test_fast_ids"])
    te_recs = [r for r in splits["test"] if r["spec_id"] in te_set]
    rt_val_all, rt_te_docs = _load_val_test_docs()
    rt_val_sub = [x for x in rt_val_all if x[1]["is_forged"]][:20] + [x for x in rt_val_all if not x[1]["is_forged"]][:20]

    # Ensure R18 also has matched val64 & rt_val_sub scores for leak-free ensemble comparison
    r18_p = MODEL_DIR / "round18_suite_preds.json"
    if (MODEL_DIR / "round18_unet_r34_aiforge.pt").is_file() and not r18_p.is_file():
        print("  Scoring baseline R18 on val64 + test fast150 for leak-free stacking...", flush=True)
        m18 = ForensicUNetR34(in_freq_ch=7, pretrained=False).to(dev)
        m18.load_state_dict(torch.load(MODEL_DIR / "round18_unet_r34_aiforge.pt", map_location=dev), strict=True)
        m18.eval()
        v18 = _eval_fast_all(m18, val_recs, rt_val_sub, dev, views=("rgb", "gray", "q85"))
        t18 = _eval_fast_all(m18, te_recs, rt_te_docs, dev, views=("rgb", "gray", "q85"))
        d18 = {"val": {}, "test": {}}
        for k in ("rgb_y", "rgb_scores", "gray_y", "gray_scores", "q85_y", "q85_scores", "rt_v2_y", "rt_v2_scores"):
            d18["val"][k] = v18.pop(k, [])
            d18["test"][k] = t18.pop(k, [])
        r18_p.write_text(json.dumps(d18), encoding="utf-8")
        del m18
        if dev == "cuda":
            torch.cuda.empty_cache()

    def _fit_stack(member_names: list[str], label: str) -> dict:
        dumps = {}
        for n in member_names:
            fp = MODEL_DIR / ("round18_suite_preds.json" if n == "round18" else f"{n}_preds.json")
            dumps[n] = json.loads(fp.read_text(encoding="utf-8"))

        def _mat(split_k: str, vw: str) -> tuple[np.ndarray, np.ndarray]:
            xs = [np.array(dumps[n][split_k][f"{vw}_scores"], dtype=np.float64) for n in member_names]
            ys = np.array(dumps[member_names[0]][split_k][f"{vw}_y"], dtype=int)
            return np.column_stack(xs), ys

        xv_all = np.vstack([_mat("val", vw)[0] for vw in ("rgb", "gray", "q85")])
        yv_all = np.concatenate([_mat("val", vw)[1] for vw in ("rgb", "gray", "q85")])
        mu, sd = xv_all.mean(axis=0), np.maximum(xv_all.std(axis=0), 1e-5)
        xv_n = (xv_all - mu) / sd

        best_c, best_cv = 0.2, -1.0
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=202623)
        for c_val in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            oof = np.zeros(len(yv_all))
            for tri, vai in skf.split(xv_n, yv_all):
                lr = LogisticRegression(C=c_val, max_iter=500)
                lr.fit(xv_n[tri], yv_all[tri])
                oof[vai] = lr.decision_function(xv_n[vai])
            auc = float(roc_auc_score(yv_all, oof))
            if auc > best_cv:
                best_cv, best_c = auc, c_val

        ens_lr = LogisticRegression(C=best_c, max_iter=500)
        ens_lr.fit(xv_n, yv_all)
        va_z = ens_lr.decision_function(xv_n)

        out_views = {}
        for vw in ("rgb", "gray", "q85"):
            xt, yt = _mat("test", vw)
            te_z = ens_lr.decision_function((xt - mu) / sd)
            cal_name, cal_p = _fit_best_calibrator(va_z, yv_all, te_z)
            ev = _eval_bin(yt.tolist(), cal_p.tolist())
            fpr_90 = 1.0
            for thr in np.sort(np.unique(cal_p)):
                pr = (cal_p >= thr).astype(int)
                if float(recall_score(yt, pr, zero_division=0)) >= 0.90:
                    fp = int(np.sum((pr == 1) & (yt == 0)))
                    tn = int(np.sum((pr == 0) & (yt == 0)))
                    fpr_90 = min(fpr_90, fp / max(fp + tn, 1))
            ev["fpr_at_rec90"] = round(float(fpr_90), 4)
            ev["brier"] = round(float(brier_score_loss(yt, cal_p)), 4)
            ev["calibrator"] = cal_name
            out_views[vw] = ev
            print(f"  [{label} {vw}] {ev}", flush=True)

        xrt_t, yrt_t = _mat("test", "rt_v2")
        rt_z = ens_lr.decision_function((xrt_t - mu) / sd)
        out_views["rt_v2_test46"] = _eval_bin(yrt_t.tolist(), rt_z.tolist())
        print(f"  [{label} RT-V2 TEST 46] {out_views['rt_v2_test46']}", flush=True)
        return {
            "members": member_names,
            "weights": {n: round(float(w), 4) for n, w in zip(member_names, ens_lr.coef_[0])},
            "best_C": best_c,
            "val_cv_auc_pooled": round(best_cv, 4),
            "test": out_views,
        }

    new_names = [f"round{c}" for c in (19, 20, 21, 22) if (MODEL_DIR / f"round{c}_preds.json").is_file()]
    assert len(new_names) >= 2, f"Need >=2 completed cycles, got {new_names}"
    ens_new = _fit_stack(new_names, "R23a(R19-R22)")
    ens_full = _fit_stack((["round18"] + new_names) if r18_p.is_file() else new_names, "R23b(R18+R19-R22)")

    cur = json.loads(SUITE_JSON.read_text(encoding="utf-8"))
    best_single_k = max([k for k in cur if k in ("R19", "R20", "R21", "R22")], key=lambda k: cur[k]["val_best_sel"])
    cid_best = int(best_single_k[1:])
    m = ForensicUNetR34(in_freq_ch=7, pretrained=False).to(dev)
    m.load_state_dict(torch.load(MODEL_DIR / f"round{cid_best}_unet_r34_aiforge.pt", map_location=dev), strict=True)
    m.eval()
    td = _load_tdoc_pos(60)
    td_res = _tdoc_metrics(lambda ip, rgb: infer_unet_page(m, rgb, dev)[1], td)
    pl = FIA_DIR / "practice" / "labels.jsonl"
    yp, sp = [], []
    for ln in pl.read_text(encoding="utf-8").splitlines():
        if not ln.strip(): continue
        r = json.loads(ln); stem = Path(r["doc"]).stem
        ip = next((FIA_DIR / "practice" / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg") if (FIA_DIR / "practice" / "images" / f"{stem}{e}").is_file()), None)
        if ip is None: continue
        s, _ = infer_unet_page(m, np.array(Image.open(ip).convert("RGB")), dev)
        yp.append(int(bool(r.get("altered", False)))); sp.append(s)
    pr_res = _eval_bin(yp, sp)
    print(f"  [Best Single {best_single_k}] TDoc-2.8M(60)={td_res} | practice/50={pr_res}", flush=True)

    r23 = {
        "round": 23,
        "name": "R23 (Cycle 5) — Val-Fit Ridge + Best Calibrator Ensemble (R19..R22 & R18+R19..R22)",
        "r23a_new_only": ens_new,
        "r23b_with_r18": ens_full,
        "best_single": best_single_k,
        "best_single_tdoc60": td_res,
        "best_single_practice50": pr_res,
    }
    cur["R23"] = r23
    SUITE_JSON.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    _save_round_log({"round": 23, "name": r23["name"], "formula": "5-fold CV Ridge + Temp/Platt/Beta cal", "backbone": "ensemble-unet-r34", "metrics": r23})
    print("=== R23 COMPLETE ===", flush=True)
    return r23


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--cycles", default="19,20,21,22,23")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--steps-per-ep", type=int, default=120)
    args = ap.parse_args()

    if args.build_cache or not (CACHE_DIR / "meta.json").is_file():
        build_fast_cache()
    if args.build_cache and not args.cycles:
        return

    for c_str in [x.strip() for x in args.cycles.split(",") if x.strip()]:
        c = int(c_str)
        if c in (19, 20, 21, 22):
            run_cycle(c, epochs=args.epochs, steps_per_ep=args.steps_per_ep)
        elif c == 23:
            run_cycle_23_ensemble()


if __name__ == "__main__":
    main()
