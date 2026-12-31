"""R17 — Fine-tune ForensicDualNet v5 (ResNet34 64px 8ch) on AIForge-Doc-v2.0.2 (GPT-Image-2).

CC BY-NC-SA 4.0 research-only fine-tune (separate checkpoint: round17_dualnet_r34_aiforge.pt).
Defeats EVERY known shortcut documented in AIForge-Doc-v2.0.2:
  1. Grouped strictly by ``page_group`` (ZERO leak between train/val/test).
  2. Excludes ``duplicate_of_training_page == true`` test rows (6 rows) AND SROIE<->FIA overlaps!
  3. **50% Greyscale-Matched Training Pairs** — eliminates the 150-page chroma shortcut so the
     model MUST learn GPT-Image-2 synthesis & patch-boundary physics!
  4. **Same-Document Paired Hard Negatives** — authentic 64x64 crops sampled directly outside
     ``bbox_xyxy`` on the forged page + matching authentic source crops!
  5. **Mild JPEG Q75-96 Recompression Aug (35%)** — hardens against real browser/WhatsApp uploads!
  6. **Retention Mix (RT-V2 + Bank)** — prevents forgetting traditional splices & clean bank PDFs!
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from scripts.eval_and_audit_aiforge import (
    AIF_DIR,
    MODEL_DIR,
    OUT_JSON as AIF_EVAL_JSON,
    SPLITS_JSON,
    _eval_bin,
    _to_gray3,
    _to_jpeg,
    build_and_audit_splits,
)
from scripts.exp_finetune_r9_r13 import _load_cached_corpus, _score_doc, create_r3_arch, swa_average_states
from scripts.exp_rounds import _save_round_log, build_forensic_tensor

PATCH_SIZE = 64


def _crop64(rgb: np.ndarray, x0: int, y0: int) -> np.ndarray:
    h, w, _ = rgb.shape
    x0 = max(0, min(w - PATCH_SIZE, x0))
    y0 = max(0, min(h - PATCH_SIZE, y0))
    c = rgb[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
    if c.shape[0] < PATCH_SIZE or c.shape[1] < PATCH_SIZE:
        c = cv2.copyMakeBorder(c, 0, PATCH_SIZE - c.shape[0], 0, PATCH_SIZE - c.shape[1], cv2.BORDER_REFLECT_101)
    return c


def _crop_pil64(im: Image.Image, x0: int, y0: int) -> np.ndarray:
    w, h = im.size
    x0 = max(0, min(w - PATCH_SIZE, x0))
    y0 = max(0, min(h - PATCH_SIZE, y0))
    if w < PATCH_SIZE or h < PATCH_SIZE:
        arr = np.array(im)
        arr = cv2.copyMakeBorder(arr, 0, max(0, PATCH_SIZE - h), 0, max(0, PATCH_SIZE - w), cv2.BORDER_REFLECT_101)
        return arr[:PATCH_SIZE, :PATCH_SIZE]
    return np.array(im.crop((x0, y0, x0 + PATCH_SIZE, y0 + PATCH_SIZE)))


def _build_aiforge_patch_cache(recs: list[dict], max_docs: int = 1800, seed: int = 202617) -> tuple[np.ndarray, np.ndarray]:
    """Extract balanced 64x64 uint8 crops with minimal RAM (direct PIL region crops + disk cache)."""
    cache_p = AIF_DIR / "r17_patch_cache.npz"
    if cache_p.is_file():
        d = np.load(cache_p)
        print(f"Loaded cached {cache_p.name}: {d['x'].shape}", flush=True)
        return d["x"], d["y"]

    rng = np.random.default_rng(seed)
    idx_order = rng.permutation(len(recs))[: min(max_docs, len(recs))]
    patches: list[np.ndarray] = []
    labels: list[int] = []

    for cnt, ii in enumerate(idx_order, 1):
        rec = recs[int(ii)]
        bx0, by0, bx1, by1 = rec["bbox_xyxy"]
        cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
        force_gray = bool(rng.random() < 0.50)
        do_jpeg = bool(rng.random() < 0.35)
        jq = int(rng.integers(75, 96)) if do_jpeg else 0

        def _prep(arr: np.ndarray) -> np.ndarray:
            if force_gray:
                arr = _to_gray3(arr)
            if do_jpeg:
                arr = _to_jpeg(arr, q=jq)
            return arr

        with Image.open(AIF_DIR / rec["forged"]) as fim, Image.open(AIF_DIR / rec["authentic"]) as aim:
            fim_c = fim.convert("RGB")
            aim_c = aim.convert("RGB")
            w, h = fim_c.size

            # Positive 1: center of GPT-Image-2 edit bbox
            patches.append(_prep(_crop_pil64(fim_c, cx - PATCH_SIZE // 2, cy - PATCH_SIZE // 2)))
            labels.append(1)

            # Positive 2: boundary patch (captures paste seam / residual shift!)
            edge_side = int(rng.integers(0, 4))
            if edge_side == 0:
                ex, ey = bx0 - PATCH_SIZE // 2 + int(rng.integers(4, 24)), cy - PATCH_SIZE // 2
            elif edge_side == 1:
                ex, ey = bx1 - PATCH_SIZE // 2 - int(rng.integers(4, 24)), cy - PATCH_SIZE // 2
            elif edge_side == 2:
                ex, ey = cx - PATCH_SIZE // 2, by0 - PATCH_SIZE // 2 + int(rng.integers(4, 24))
            else:
                ex, ey = cx - PATCH_SIZE // 2, by1 - PATCH_SIZE // 2 - int(rng.integers(4, 24))
            patches.append(_prep(_crop_pil64(fim_c, ex, ey)))
            labels.append(1)

            # Hard Negative 1: exact SAME bbox location on the paired authentic source!
            patches.append(_prep(_crop_pil64(aim_c, cx - PATCH_SIZE // 2, cy - PATCH_SIZE // 2)))
            labels.append(0)

            # Hard Negative 2: unedited region of the SAME forged image (outside bbox + margin)!
            neg_c = None
            for _ in range(12):
                nx = int(rng.integers(0, max(1, w - PATCH_SIZE)))
                ny = int(rng.integers(0, max(1, h - PATCH_SIZE)))
                if nx + PATCH_SIZE < bx0 - 16 or nx > bx1 + 16 or ny + PATCH_SIZE < by0 - 16 or ny > by1 + 16:
                    neg_c = _prep(_crop_pil64(fim_c, nx, ny))
                    break
            if neg_c is None:
                neg_c = _prep(_crop_pil64(aim_c, int(rng.integers(0, max(1, w - PATCH_SIZE))), int(rng.integers(0, max(1, h - PATCH_SIZE)))))
            patches.append(neg_c)
            labels.append(0)

        if cnt % 400 == 0:
            gc.collect()
            print(f"  patched {cnt}/{len(idx_order)} docs...", flush=True)

    x_arr = np.stack(patches, axis=0)
    y_arr = np.array(labels, dtype=np.float32)
    np.savez(cache_p, x=x_arr, y=y_arr)
    return x_arr, y_arr


class _Patch8ChDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        aif_rgb: np.ndarray,
        aif_y: np.ndarray,
        ret_8ch: np.ndarray | None = None,
        ret_y: np.ndarray | None = None,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.aif_rgb = aif_rgb
        self.aif_y = aif_y
        self.ret_8ch = ret_8ch
        self.ret_y = ret_y
        self.n_aif = len(aif_rgb)
        self.n_ret = len(ret_8ch) if ret_8ch is not None else 0
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return self.n_aif + self.n_ret

    def __getitem__(self, i: int):
        rng = np.random.default_rng(self.seed + (i * 2654435761) % 999983)
        if i < self.n_aif:
            rgb = self.aif_rgb[i]
            if self.augment:
                if rng.random() < 0.5:
                    rgb = np.ascontiguousarray(rgb[:, ::-1])
                if rng.random() < 0.35:
                    rgb = np.ascontiguousarray(rgb[::-1, :])
            ten = build_forensic_tensor(rgb, with_fft=False)  # [8, 64, 64] float32 [0..1]
            return torch.from_numpy(ten), torch.tensor(self.aif_y[i], dtype=torch.float32), torch.tensor(0, dtype=torch.long)
        j = i - self.n_aif
        assert self.ret_8ch is not None and self.ret_y is not None
        ten = self.ret_8ch[j].astype(np.float32) / 255.0
        if self.augment:
            if rng.random() < 0.5:
                ten = np.ascontiguousarray(ten[:, :, ::-1])
            if rng.random() < 0.35:
                ten = np.ascontiguousarray(ten[:, ::-1, :])
        return torch.from_numpy(ten), torch.tensor(self.ret_y[j], dtype=torch.float32), torch.tensor(1, dtype=torch.long)


def _focal_wmw_loss(logits: torch.Tensor, y: torch.Tensor, dom: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, y * 0.97 + 0.015, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(y > 0.5, p, 1.0 - p).clamp(1e-4, 1.0 - 1e-4)
    focal = ((1.0 - pt) ** 2.0 * bce).mean()

    auc_num = logits.sum() * 0.0
    w_sum = 0.0
    for d_id, w in ((0, 1.0), (1, 0.5)):  # 0=AIForge, 1=retention (RT-V2+Bank)
        m = dom == d_id
        if not m.any():
            continue
        pos = logits[m][y[m] > 0.5]
        neg = logits[m][y[m] <= 0.5]
        if len(pos) > 0 and len(neg) > 0:
            auc_num = auc_num + w * F.softplus((1.5 - (pos[:, None] - neg[None, :])) / 0.85).mean()
            w_sum += w
    auc_l = (auc_num / w_sum) if w_sum > 0 else (logits.sum() * 0.0)
    reg = F.relu(logits.abs() - 7.0).pow(2).mean()
    return focal + 0.85 * auc_l + 0.01 * reg


def _eval_doc_pairs(model: nn.Module, recs: list[dict], dev: str, view: str = "rgb", stride: int = 56) -> tuple[dict, list[int], list[float]]:
    yt, sc = [], []
    for rec in recs:
        for is_f, key in ((0, "authentic"), (1, "forged")):
            rgb = np.array(Image.open(AIF_DIR / rec[key]).convert("RGB"))
            if view == "gray":
                rgb = _to_gray3(rgb)
            elif view == "q85":
                rgb = _to_jpeg(rgb, q=85)
            out = _score_doc(model, rgb, dev, stride=stride, tta=(stride <= 64))
            yt.append(is_f)
            sc.append(float(out["lse_logit"]))
    return _eval_bin(yt, sc), yt, sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--max-docs", type=int, default=2250)
    ap.add_argument("--full-test", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8")) if SPLITS_JSON.is_file() else build_and_audit_splits()
    tr_recs = splits["train"]
    va_recs = splits["val"][:120]  # deterministic page_group-disjoint val subset
    if args.full_test:
        te_recs = splits["test"]
    else:
        fset = set(splits["test_fast_ids"])
        te_recs = [r for r in splits["test"] if r["spec_id"] in fset]

    print(f"\n=== R17: Fine-tune ForensicDualNet v5-R3 (ResNet34 64px 8ch) on AIForge-Doc-v2 ({args.epochs} ep) ===", flush=True)
    print(f"Splits: train={len(tr_recs)} | val={len(va_recs)} | test={len(te_recs)} | dev={dev}", flush=True)

    aif_x, aif_y = _build_aiforge_patch_cache(tr_recs, max_docs=args.max_docs)
    aif_d = np.zeros(len(aif_y), dtype=np.int64)
    print(f"AIForge paired patches built: {aif_x.shape} (pos={int(aif_y.sum())}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Mix 20% retention patches from cached RT-V2 + clean bank PDFs (prevents catastrophic forgetting!)
    ret_x, ret_y = None, None
    try:
        cached = _load_cached_corpus()
        cx, cy, cd = cached[0], cached[1], cached[2]
        rng = np.random.default_rng(202617)
        rt_idx = np.where((cd == 0) | (cd == 2))[0]
        pick = rng.choice(rt_idx, size=min(2400, len(rt_idx)), replace=False)
        ret_x = cx[pick]
        ret_y = cy[pick].astype(np.float32)
        print(f"Retention mix loaded: {len(ret_y)} RT-V2+Bank patches", flush=True)
    except Exception as e:
        print(f"Retention cache skipped: {e}", flush=True)

    model = create_r3_arch(pretrained=False).to(dev)
    model.load_state_dict(torch.load(MODEL_DIR / "round3_model.pt", map_location=dev), strict=True)
    print("Loaded base checkpoint: round3_model.pt", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8e-6)

    best_val = -1.0
    best_state = None
    swa_states = []
    hist = []

    for ep in range(1, args.epochs + 1):
        dl = DataLoader(
            _Patch8ChDataset(aif_x, aif_y, ret_x, ret_y, augment=True, seed=ep * 1009),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=(dev == "cuda"),
        )
        model.train()
        tot_l = 0.0
        for bx, by, bd in dl:
            bx = bx.to(dev, non_blocking=True)
            by = by.to(dev, non_blocking=True)
            bd = bd.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                lg = model(bx).squeeze(-1)
                loss = _focal_wmw_loss(lg.float(), by, bd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_l += float(loss.item())
        sched.step()
        avg_l = tot_l / max(len(dl), 1)
        print(f"  [R17 ep {ep}/{args.epochs}] loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} ({time.perf_counter()-t0:.0f}s)", flush=True)

        if ep in (2, 4, 6, args.epochs):
            # Strict val selection on GRAYSCALE + RGB (zero chroma shortcut peeking!)
            ev_rgb, _, _ = _eval_doc_pairs(model, va_recs, dev, "rgb", stride=96)
            ev_gry, _, _ = _eval_doc_pairs(model, va_recs, dev, "gray", stride=96)
            sel = 0.5 * (ev_rgb["roc_auc"] or 0.0) + 0.5 * (ev_gry["roc_auc"] or 0.0)
            print(f"    VAL rgb_auc={ev_rgb['roc_auc']} gray_auc={ev_gry['roc_auc']} sel={sel:.4f}", flush=True)
            hist.append({"ep": ep, "loss": round(avg_l, 4), "val_rgb": ev_rgb["roc_auc"], "val_gray": ev_gry["roc_auc"], "sel": round(sel, 4)})
            if ep >= args.epochs - 4:
                swa_states.append({k: v.cpu().clone() for k, v in model.state_dict().items()})
            if sel > best_val:
                best_val = sel
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    chosen = best_state
    chosen_tag = "best_ep"
    if len(swa_states) >= 2:
        sw = swa_average_states(swa_states)
        model.load_state_dict(sw)
        ev_r, _, _ = _eval_doc_pairs(model, va_recs, dev, "rgb", stride=96)
        ev_g, _, _ = _eval_doc_pairs(model, va_recs, dev, "gray", stride=96)
        sel_sw = 0.5 * (ev_r["roc_auc"] or 0.0) + 0.5 * (ev_g["roc_auc"] or 0.0)
        print(f"  [R17-SWA] val_rgb={ev_r['roc_auc']} val_gray={ev_g['roc_auc']} sel={sel_sw:.4f}", flush=True)
        if sel_sw >= best_val:
            chosen = sw
            chosen_tag = "SWA"

    ckpt = MODEL_DIR / "round17_dualnet_r34_aiforge.pt"
    torch.save(chosen, ckpt)
    model.load_state_dict(chosen)

    # Full blind evaluation across RGB, Grayscale, JPEG Q85 + retention check on RT-V2 TEST 46!
    te_out: dict = {"n_pairs": len(te_recs), "chosen": chosen_tag, "views": {}}
    preds_dump: dict = {}
    for vw in ("rgb", "gray", "q85"):
        ev_t, yt, sc = _eval_doc_pairs(model, te_recs, dev, vw)
        te_out["views"][vw] = ev_t
        preds_dump[f"{vw}_y"] = yt
        preds_dump[f"{vw}_scores"] = [round(x, 5) for x in sc]
        print(f"  [R17 TEST {vw}] {json.dumps(ev_t)}", flush=True)

    # Check RT-V2 TEST 46 retention!
    from scripts.exp_finetune_r9_r13 import _load_val_test_docs
    _, rt_test_docs = _load_val_test_docs()
    yt_rt, sc_rt = [], []
    for root, r in rt_test_docs:
        rgb = np.array(Image.open(root / r["image"]).convert("RGB"))
        sc_rt.append(float(_score_doc(model, rgb, dev, stride=56, tta=True)["lse_logit"]))
        yt_rt.append(1 if r["is_forged"] else 0)
    te_out["rt_v2_test46"] = _eval_bin(yt_rt, sc_rt)
    print(f"  [R17 RT-V2 TEST 46 retention] {json.dumps(te_out['rt_v2_test46'])}", flush=True)

    (MODEL_DIR / "round17_preds.json").write_text(json.dumps(preds_dump), encoding="utf-8")
    cur = json.loads(AIF_EVAL_JSON.read_text(encoding="utf-8")) if AIF_EVAL_JSON.is_file() else {}
    tag = "full607" if args.full_test else "fast150"
    cur.setdefault(tag, {})["r17_dualnet_ft"] = te_out
    AIF_EVAL_JSON.write_text(json.dumps(cur, indent=2), encoding="utf-8")

    _save_round_log({
        "round": 17,
        "name": f"R17 — ForensicDualNet v5-R3 (64px 8ch) FT on AIForge-Doc-v2 (CC BY-NC-SA, {chosen_tag})",
        "formula": "From R3 | 50% gray-matched paired hard negs + 35% JPEG aug + 20% RT-V2/Bank retention | Focal+0.85*WMW",
        "backbone": "resnet34-8ch",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": hist,
        "metrics": te_out,
    })
    print(f"=== R17 COMPLETE in {time.perf_counter()-t0:.1f}s -> saved {ckpt.name} ===", flush=True)
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
