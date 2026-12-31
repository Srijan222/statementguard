"""R18 — Fine-tune ForensicUNetR34 (10ch, from R14c) on AIForge-Doc-v2.0.2 (GPT-Image-2).

CC BY-NC-SA 4.0 research-only pixel-localization fine-tune (round18_unet_r34_aiforge.pt).
Measures true pixel-level localization + document ROC-AUC on **RGB**, **Greyscale**
(no chroma shortcut!), AND **JPEG Q85** (real upload compression!) against zero-shot R14c
and Scam.AI's published TruFor (0.599) / DocTamper (0.585) / Human (0.501) baselines.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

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
from scripts.exp_r13_r14_suite import (
    ForensicUNetR34,
    WIN_SIZE,
    build_10ch_forensic_tensor,
    infer_unet_page,
    swa_average_states,
)
from scripts.exp_r14c_tdoc_finetune import _refinement_loss
from scripts.exp_rounds import _save_round_log


class _AIForgeSegDataset(Dataset):
    """Yields balanced 384x384 10ch crops from paired authentic/forged AIForge docs."""

    def __init__(self, recs: list[dict], win: int = WIN_SIZE, seed: int = 42) -> None:
        # 2 entries per pair: (rec, is_forged=1) and (rec, is_forged=0) -> exact 50/50!
        self.items = [(r, 1) for r in recs] + [(r, 0) for r in recs]
        self.win = win
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rec, is_f = self.items[idx]
        rng = np.random.default_rng(self.seed + idx * 7919 + int(time.time_ns() % 999983))
        src_key = "forged" if is_f else "authentic"
        with Image.open(AIF_DIR / rec[src_key]) as _im:
            rgb = np.array(_im.convert("RGB"))
        h0, w0, _ = rgb.shape
        sc = 1.0
        if max(h0, w0) > 1280:
            sc = 1280.0 / max(h0, w0)
            rgb = cv2.resize(rgb, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape

        # Defeat chroma shortcut (50% greyscale matching) + compression shortcut (35% JPEG aug)
        if rng.random() < 0.50:
            rgb = _to_gray3(rgb)
        if rng.random() < 0.35:
            rgb = _to_jpeg(rgb, q=int(rng.integers(75, 96)))

        mask = np.zeros((h, w), dtype=np.uint8)
        if is_f:
            with Image.open(AIF_DIR / rec["mask"]) as _mm:
                m_raw = np.array(_mm.convert("L"))
            m_rs = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (m_rs > 127).astype(np.uint8)

        # Pad if smaller than crop window
        if h < self.win or w < self.win:
            ph, pw = max(0, self.win - h), max(0, self.win - w)
            rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            h, w, _ = rgb.shape

        # Center crop tightly around bbox_xyxy for BOTH forged (pos) & authentic (exact matched hard neg!)
        bx0, by0, bx1, by1 = [int(v * sc) for v in rec["bbox_xyxy"]]
        cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
        if rng.random() < 0.85:
            y0 = min(max(0, cy - self.win // 2 + int(rng.integers(-64, 65))), h - self.win)
            x0 = min(max(0, cx - self.win // 2 + int(rng.integers(-64, 65))), w - self.win)
        else:
            y0 = int(rng.integers(0, h - self.win + 1))
            x0 = int(rng.integers(0, w - self.win + 1))

        rgb_c = rgb[y0 : y0 + self.win, x0 : x0 + self.win]
        m_c = mask[y0 : y0 + self.win, x0 : x0 + self.win]

        if rng.random() < 0.5:
            rgb_c = np.ascontiguousarray(rgb_c[:, ::-1])
            m_c = np.ascontiguousarray(m_c[:, ::-1])
        if rng.random() < 0.35:
            rgb_c = np.ascontiguousarray(rgb_c[::-1, :])
            m_c = np.ascontiguousarray(m_c[::-1, :])

        ten = build_10ch_forensic_tensor(rgb_c)
        return torch.from_numpy(ten), torch.from_numpy(m_c[None].astype(np.float32)), torch.tensor(1.0 if m_c.sum() >= 12 else 0.0)


def _eval_unet_pairs(model: torch.nn.Module, recs: list[dict], dev: str, view: str = "rgb") -> tuple[dict, list[int], list[float]]:
    yt, sc = [], []
    pix_aucs, hits, ratios = [], [], []
    for rec in recs:
        for is_f, key in ((0, "authentic"), (1, "forged")):
            with Image.open(AIF_DIR / rec[key]) as _im:
                rgb = np.array(_im.convert("RGB"))
            if view == "gray":
                rgb = _to_gray3(rgb)
            elif view == "q85":
                rgb = _to_jpeg(rgb, q=85)
            val, pmap = infer_unet_page(model, rgb, dev)
            yt.append(is_f)
            sc.append(float(val))
            if is_f == 1:
                a, h1, r = _pixel_loc_metrics(pmap, AIF_DIR / rec["mask"])
                pix_aucs.append(a)
                hits.append(h1)
                ratios.append(r)
    ev = _eval_bin(yt, sc)
    yt_a, sc_a = np.array(yt), np.array(sc)
    ev["auth_med"] = round(float(np.median(sc_a[yt_a == 0])), 4)
    ev["forg_med"] = round(float(np.median(sc_a[yt_a == 1])), 4)
    if pix_aucs:
        ev["pixel_loc"] = {
            "mean_pix_auc": round(float(np.mean(pix_aucs)), 4),
            "median_pix_auc": round(float(np.median(pix_aucs)), 4),
            "top1pct_hit": round(float(np.mean(hits)), 4),
            "mean_contrast": round(float(np.mean(ratios)), 3),
        }
    return ev, yt, sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--pairs-per-epoch", type=int, default=650)
    ap.add_argument("--enc-lr", type=float, default=3.5e-5)
    ap.add_argument("--dec-lr", type=float, default=1.4e-4)
    ap.add_argument("--full-test", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8")) if SPLITS_JSON.is_file() else build_and_audit_splits()
    tr_recs = splits["train"]
    va_recs = splits["val"][:80]
    if args.full_test:
        te_recs = splits["test"]
    else:
        fset = set(splits["test_fast_ids"])
        te_recs = [r for r in splits["test"] if r["spec_id"] in fset]

    print(f"\n=== R18: Fine-tune ForensicUNetR34 (10ch, from R14c) on AIForge-Doc-v2 ({args.epochs} ep, {args.pairs_per_epoch} pairs/ep) ===", flush=True)
    model = ForensicUNetR34(in_freq_ch=7, pretrained=False).to(dev)
    base_ck = MODEL_DIR / "round14c_unet_r34_ft.pt"
    model.load_state_dict(torch.load(base_ck, map_location=dev), strict=True)
    print(f"Loaded starting checkpoint: {base_ck.name}", flush=True)

    enc_p, dec_p = [], []
    for name, p in model.named_parameters():
        (enc_p if name.startswith(("stem.", "enc1.", "enc2.", "enc3.", "enc4.")) else dec_p).append(p)
    opt = torch.optim.AdamW(
        [{"params": enc_p, "lr": args.enc_lr}, {"params": dec_p, "lr": args.dec_lr}],
        weight_decay=2e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8e-6)
    rng = np.random.default_rng(202618)

    best_sel = -1.0
    best_state = None
    swa_states = []
    hist = []

    for ep in range(1, args.epochs + 1):
        pick_idx = rng.choice(len(tr_recs), size=min(args.pairs_per_epoch, len(tr_recs)), replace=False)
        ep_recs = [tr_recs[int(i)] for i in pick_idx]
        dl = DataLoader(
            _AIForgeSegDataset(ep_recs, win=WIN_SIZE, seed=ep * 1511),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=(dev == "cuda"),
        )
        model.train()
        tot_l, tot_p = 0.0, 0.0
        opt.zero_grad(set_to_none=True)
        for bi, (bx, by, yi) in enumerate(dl, 1):
            bx, by, yi = bx.to(dev, non_blocking=True), by.to(dev, non_blocking=True), yi.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                lg, aux = model(bx)
                loss, pm = _refinement_loss(lg, aux, by, yi)
            (loss / args.grad_accum).backward()
            if bi % args.grad_accum == 0 or bi == len(dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot_l += float(loss.item())
            tot_p += pm
            if bi % 75 == 0 or bi == len(dl):
                print(f"    ep{ep} batch {bi}/{len(dl)} loss={tot_l/bi:.4f} p={tot_p/bi:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        sched.step()

        ev_r, _, _ = _eval_unet_pairs(model, va_recs, dev, "rgb")
        ev_g, _, _ = _eval_unet_pairs(model, va_recs, dev, "gray")
        sel = 0.5 * (ev_r["roc_auc"] or 0.0) + 0.5 * (ev_g["roc_auc"] or 0.0)
        print(
            f"  [R18 ep {ep}/{args.epochs}] val_rgb={ev_r['roc_auc']} (pix={ev_r['pixel_loc']['mean_pix_auc']}) "
            f"val_gray={ev_g['roc_auc']} (pix={ev_g['pixel_loc']['mean_pix_auc']}) sel={sel:.4f}",
            flush=True,
        )
        hist.append({
            "ep": ep,
            "loss": round(tot_l / max(len(dl), 1), 4),
            "val_rgb": ev_r["roc_auc"],
            "val_gray": ev_g["roc_auc"],
            "val_pix_rgb": ev_r["pixel_loc"]["mean_pix_auc"],
            "val_pix_gray": ev_g["pixel_loc"]["mean_pix_auc"],
            "sel": round(sel, 4),
        })
        if ep >= max(1, args.epochs - 2):
            swa_states.append({k: v.cpu().clone() for k, v in model.state_dict().items()})
        if sel > best_sel:
            best_sel = sel
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    chosen, chosen_tag = best_state, "best_ep"
    if len(swa_states) >= 2:
        sw = swa_average_states(swa_states)
        model.load_state_dict(sw)
        ev_r, _, _ = _eval_unet_pairs(model, va_recs, dev, "rgb")
        ev_g, _, _ = _eval_unet_pairs(model, va_recs, dev, "gray")
        sel_sw = 0.5 * (ev_r["roc_auc"] or 0.0) + 0.5 * (ev_g["roc_auc"] or 0.0)
        print(f"  [R18-SWA] val_rgb={ev_r['roc_auc']} val_gray={ev_g['roc_auc']} sel={sel_sw:.4f}", flush=True)
        if sel_sw >= best_sel:
            chosen, chosen_tag = sw, "SWA"

    ckpt = MODEL_DIR / "round18_unet_r34_aiforge.pt"
    torch.save(chosen, ckpt)
    model.load_state_dict(chosen)

    te_out: dict = {"n_pairs": len(te_recs), "chosen": chosen_tag, "views": {}}
    preds_dump: dict = {}
    for vw in ("rgb", "gray", "q85"):
        ev_t, yt, sc = _eval_unet_pairs(model, te_recs, dev, vw)
        te_out["views"][vw] = ev_t
        preds_dump[f"{vw}_y"] = yt
        preds_dump[f"{vw}_scores"] = [round(x, 5) for x in sc]
        print(f"  [R18 TEST {vw}] {json.dumps(ev_t)}", flush=True)

    (MODEL_DIR / "round18_preds.json").write_text(json.dumps(preds_dump), encoding="utf-8")
    cur = json.loads(AIF_EVAL_JSON.read_text(encoding="utf-8")) if AIF_EVAL_JSON.is_file() else {}
    tag = "full607" if args.full_test else "fast150"
    cur.setdefault(tag, {})["r18_unet_ft"] = te_out
    AIF_EVAL_JSON.write_text(json.dumps(cur, indent=2), encoding="utf-8")

    _save_round_log({
        "round": 18,
        "name": f"R18 — ForensicUNetR34 (10ch, from R14c) FT on AIForge-Doc-v2 (CC BY-NC-SA, {chosen_tag})",
        "formula": "From R14c | 50% gray-matched paired crops + 35% JPEG aug | EdgeBCE(pw=4)+Dice+Lovasz128+DocSoftAUC",
        "backbone": "resnet34-unet",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": hist,
        "metrics": te_out,
    })
    print(f"=== R18 COMPLETE in {time.perf_counter()-t0:.1f}s -> saved {ckpt.name} ===", flush=True)
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
