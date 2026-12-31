"""MIT-licensed adapter for ``Jason37437/RiSE`` (NeurIPS 2026 RiSE-9, DINOv3 ViT-L/16).

Self-contained zero-gated-download loader:
  - Instantiates DINOv3 ViT-L/16 locally via ``DINOv3ViTConfig`` (no Meta gated HF auth).
  - Loads all tensors strictly (``strict=True``) from ``backend/models/rise9/RiSE-9.pth``.
  - Runs all 9 residual subspace experts via Latent Perturbation Confidence (LPC) routing
    on 512x512 tiled windows (sequential expert pass keeps VRAM low on 8 GB RTX 4060).
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "rise9"
VENDOR_DIR = Path(__file__).resolve().parent / "rise_vendor"
RISE9_CKPT = MODELS_DIR / "RiSE-9.pth"
RISE9_CFG = MODELS_DIR / "RiSE-9.json"


class RiSEAdapter:
    _lock = threading.Lock()
    _model = None
    _device = "cpu"
    _load_stats: dict = {}
    _load_error: Optional[str] = None

    @classmethod
    def ensure_loaded(cls, device: Optional[str] = None) -> bool:
        if cls._model is not None:
            return True
        with cls._lock:
            if cls._model is not None:
                return True
            try:
                import torch

                if not (RISE9_CKPT.is_file() and RISE9_CFG.is_file()):
                    cls._load_error = f"Missing RiSE-9.pth / RiSE-9.json in {MODELS_DIR}"
                    return False

                vpath = str(VENDOR_DIR)
                if vpath not in sys.path:
                    sys.path.insert(0, vpath)

                from rise.checkpoint import load_model  # type: ignore
                from rise.config import ModelConfig  # type: ignore

                dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
                cfg = ModelConfig.read(str(RISE9_CFG))
                model, meta = load_model(str(RISE9_CKPT), config=cfg, device=dev)
                cls._model = model
                cls._device = dev
                cls._load_stats = meta
                return True
            except Exception as exc:
                cls._load_error = str(exc)
                logger.exception("RiSE-9 load failed")
                return False

    @classmethod
    def infer_rgb(cls, rgb_u8: np.ndarray, tile: int = 512, stride: int = 384, single_resize: bool = False, gh_order: int = 5) -> dict:
        import torch

        if not cls.ensure_loaded():
            raise RuntimeError(cls._load_error or "RiSE-9 unavailable")

        from rise.inference import predict  # type: ignore

        h0, w0, _ = rgb_u8.shape
        rgb = rgb_u8
        if single_resize:
            rgb_512 = cv2.resize(rgb, (tile, tile), interpolation=cv2.INTER_AREA)
            im_t = torch.from_numpy(np.transpose(rgb_512.astype(np.float32), (2, 0, 1))).unsqueeze(0).to(cls._device)
            res = predict(cls._model, im_t, gh_order=gh_order, mode="sequential")
            pmap = res["probability"][0].float().cpu().numpy()
            exp_id = int(res["expert_id"][0].item())
            flat = pmap.reshape(-1)
            return {
                "top01": round(float(np.mean(np.partition(flat, -max(1, len(flat) // 1000))[-max(1, len(flat) // 1000) :])), 5),
                "top1": round(float(np.mean(np.partition(flat, -max(1, len(flat) // 100))[-max(1, len(flat) // 100) :])), 5),
                "pmax": round(float(np.max(flat)), 5),
                "p_med": round(float(np.median(flat)), 5),
                "area50": round(float(np.mean(flat >= 0.5)), 5),
                "expert_id": exp_id,
            }
        if max(h0, w0) > 1024:
            sc = 1024.0 / max(h0, w0)
            rgb = cv2.resize(rgb_u8, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape
        # Resize single square 512x512 OR pad/tile when large (keep fast: up to 4 tiles!)
        if h <= tile and w <= tile:
            rgb_512 = cv2.resize(rgb, (tile, tile), interpolation=cv2.INTER_AREA)
            im_t = torch.from_numpy(np.transpose(rgb_512.astype(np.float32), (2, 0, 1))).unsqueeze(0).to(cls._device)
            res = predict(cls._model, im_t, gh_order=5, mode="sequential")
            pmap = res["probability"][0].float().cpu().numpy()
            pmap = cv2.resize(pmap, (w, h), interpolation=cv2.INTER_LINEAR)
            exp_id = int(res["expert_id"][0].item())
        else:
            pad_h, pad_w = max(0, tile - h), max(0, tile - w)
            rgb_p = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            hp, wp, _ = rgb_p.shape
            # Fast 512x512 covering grid (max ~4-6 tiles on 1024px)
            ys = sorted(set([0, max(0, hp - tile)])) if hp <= tile * 2 else list(range(0, hp - tile + 1, stride)) + [hp - tile]
            xs = sorted(set([0, max(0, wp - tile)])) if wp <= tile * 2 else list(range(0, wp - tile + 1, stride)) + [wp - tile]
            ys = sorted(set(ys))
            xs = sorted(set(xs))
            acc = np.zeros((hp, wp), dtype=np.float32)
            cnt = np.zeros((hp, wp), dtype=np.float32)
            w1 = np.hanning(tile + 2)[1:-1].astype(np.float32) + 0.15
            blend = np.outer(w1, w1).astype(np.float32)
            exp_id = -1
            for y0 in ys:
                for x0 in xs:
                    crop = rgb_p[y0 : y0 + tile, x0 : x0 + tile]
                    im_t = torch.from_numpy(np.transpose(crop.astype(np.float32), (2, 0, 1))).unsqueeze(0).to(cls._device)
                    res = predict(cls._model, im_t, gh_order=5, mode="sequential")
                    p_k = res["probability"][0].float().cpu().numpy()
                    exp_id = int(res["expert_id"][0].item())
                    acc[y0 : y0 + tile, x0 : x0 + tile] += p_k * blend
                    cnt[y0 : y0 + tile, x0 : x0 + tile] += blend
            pmap = (acc / np.maximum(cnt, 1e-6))[:h, :w]

        flat = pmap.reshape(-1)
        top01 = float(np.mean(np.partition(flat, -max(1, len(flat) // 1000))[-max(1, len(flat) // 1000) :]))
        top1 = float(np.mean(np.partition(flat, -max(1, len(flat) // 100))[-max(1, len(flat) // 100) :]))
        pmax = float(np.max(flat))
        p_med = float(np.median(flat))
        area50 = float(np.mean(flat >= 0.5))
        return {
            "top01": round(top01, 5),
            "top1": round(top1, 5),
            "pmax": round(pmax, 5),
            "p_med": round(p_med, 5),
            "area50": round(area50, 5),
            "expert_id": exp_id,
        }
