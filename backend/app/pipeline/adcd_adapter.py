"""MIT-licensed ICCV 2025 ADCD-Net adapter (Adaptive DCT + Hierarchical Content Disentanglement).

Loads ``backend/models/adcd_net/ADCDNet.pth`` + ``docres.pkl`` using the vendored
MIT source in ``app/pipeline/adcd_vendor/`` (preserving original MIT LICENSE).
Pure Python + SciPy vectorized 8x8 Y-channel quantized DCT (zero jpeg2dct C build needed on Windows!).

All inference uses 512x512 square tiles (required by ``FPH``'s ``repeat_interleave(h//8)``
quantization-table embedding), clamped ``qt in [0..63]``, ``dct in [0..20]``.
"""

from __future__ import annotations

import logging
import sys
import threading
import types
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "adcd_net"
VENDOR_DIR = Path(__file__).resolve().parent / "adcd_vendor"
ADCD_CKPT = MODELS_DIR / "ADCDNet.pth"
R15_FT_CKPT = Path(__file__).resolve().parent.parent.parent / "models" / "round15_adcd_ft.pt"
DOCRES_CKPT = MODELS_DIR / "docres.pkl"
CLF_JSON = MODELS_DIR / "heatmap_clf.json"

# Standard JPEG luma quantization table (ISO/IEC 10918-1, Q=50 base)
_STD_LUMA_Q50 = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)


def _std_qt_for_quality(q: int) -> np.ndarray:
    s = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    tb = np.floor((_STD_LUMA_Q50 * s + 50.0) / 100.0)
    return np.clip(tb, 1, 255).astype(np.int32)


def _dct_matrix_8() -> np.ndarray:
    d = np.zeros((8, 8), dtype=np.float32)
    for k in range(8):
        alpha = np.sqrt(1.0 / 8.0) if k == 0 else np.sqrt(2.0 / 8.0)
        for n in range(8):
            d[k, n] = alpha * np.cos(np.pi * (2 * n + 1) * k / 16.0)
    return d


_DCT_M = _dct_matrix_8()


def _compute_quantized_y_dct(rgb_u8: np.ndarray, qt: np.ndarray) -> np.ndarray:
    """Vectorized 8x8 Y-channel quantized DCT coefficients abs-clamped to [0..20]."""
    r = rgb_u8[:, :, 0].astype(np.float32)
    g = rgb_u8[:, :, 1].astype(np.float32)
    b = rgb_u8[:, :, 2].astype(np.float32)
    y = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
    h, w = y.shape
    bh, bw = h // 8, w // 8
    blocks = y[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)  # [bh, bw, 8, 8]
    # Exact 2D DCT: D @ block @ D.T
    coeffs = np.einsum("ij,abjk,lk->abil", _DCT_M, blocks, _DCT_M)
    q_f = np.maximum(qt.astype(np.float32), 1.0)[None, None, :, :]
    q_dct = np.rint(coeffs / q_f).astype(np.int32)
    out = np.zeros((h, w), dtype=np.int64)
    out[: bh * 8, : bw * 8] = np.clip(np.abs(q_dct.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)), 0, 20)
    return out


def _fast_text_mask(rgb_u8: np.ndarray) -> np.ndarray:
    """Fast CPU adaptive ink mask [H, W] uint8 (0/1) when external OCR boxes are absent."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)
    # Light dilation to cover anti-aliased glyph halos
    return cv2.dilate(bw, np.ones((3, 3), np.uint8), iterations=1)


class ADCDNetAdapter:
    _lock = threading.Lock()
    _model = None
    _device = "cpu"
    _load_stats: dict = {}
    _load_error: Optional[str] = None
    _clf: Optional[dict] = None

    @classmethod
    def ensure_loaded(cls, device: Optional[str] = None, use_r15_ft: bool = False) -> bool:
        if cls._model is not None:
            return True
        with cls._lock:
            if cls._model is not None:
                return True
            try:
                import torch

                if not (ADCD_CKPT.is_file() and DOCRES_CKPT.is_file()):
                    cls._load_error = f"Missing ADCDNet.pth or docres.pkl in {MODELS_DIR}"
                    return False

                # Register isolated vendor path & stub training-only loss.focal_loss / cfg
                vpath = str(VENDOR_DIR)
                if vpath not in sys.path:
                    sys.path.insert(0, vpath)

                cfg_mod = types.ModuleType("cfg")
                cfg_mod.docres_ckpt_path = str(DOCRES_CKPT)
                sys.modules["cfg"] = cfg_mod

                if "loss" not in sys.modules:
                    loss_pkg = types.ModuleType("loss")
                    fl_mod = types.ModuleType("loss.focal_loss")
                    import torch.nn.functional as _F

                    fl_mod.torch = torch
                    fl_mod.F = _F
                    fl_mod.supcon_parallel = lambda *a, **kw: 0.0
                    loss_pkg.focal_loss = fl_mod
                    sys.modules["loss"] = loss_pkg
                    sys.modules["loss.focal_loss"] = fl_mod

                from model.model import ADCDNet  # type: ignore

                dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
                model = ADCDNet()
                raw = torch.load(str(ADCD_CKPT), map_location="cpu", weights_only=False)
                if isinstance(raw, dict):
                    sd = raw.get("model", raw.get("model_state", raw.get("state_dict", raw)))
                else:
                    sd = raw
                clean_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
                miss, unexp = model.load_state_dict(clean_sd, strict=False)
                if len(miss) > 20:
                    raise RuntimeError(f"ADCDNet checkpoint mismatch: missing={len(miss)}, unexpected={len(unexp)}, loaded={len(clean_sd)}")
                ckpt_tag = "ADCD-Net ZS"
                if use_r15_ft and R15_FT_CKPT.is_file():
                    ft_sd = torch.load(str(R15_FT_CKPT), map_location="cpu", weights_only=False)
                    model.load_state_dict(ft_sd, strict=True)
                    ckpt_tag = "ADCD-Net R15-FT"
                model.to(dev).eval()
                cls._model = model
                cls._device = dev
                cls._load_stats = {
                    "loaded_keys": len(clean_sd),
                    "missing": len(miss),
                    "unexpected": len(unexp),
                    "device": dev,
                    "weights": ckpt_tag,
                }
                if CLF_JSON.is_file():
                    import json

                    cls._clf = json.loads(CLF_JSON.read_text(encoding="utf-8"))
                return True
            except Exception as exc:
                cls._load_error = str(exc)
                logger.exception("ADCD-Net load failed")
                return False

    @classmethod
    def weights_cached(cls) -> bool:
        return ADCD_CKPT.is_file() and DOCRES_CKPT.is_file()

    @classmethod
    def analyze_page(
        cls,
        rgb_u8: np.ndarray,
        page_num: int,
        application_id: str,
        out_dir: Path,
        *,
        version_tag: str = "v1",
        device_pref: str = "auto",
        use_r15_ft: bool = True,
        qt: Optional[np.ndarray] = None,
    ) -> tuple[list, Optional[str], float, Optional[str]]:
        """Run opt-in ADCD-Net inference on one page -> (anomalies, heatmap_url, top01, device_label)."""
        import torch
        from app.schemas import Anomaly, BBox

        want_cuda = device_pref in ("auto", "cuda") and torch.cuda.is_available()
        dev = "cuda" if want_cuda else "cpu"
        if not cls.ensure_loaded(device=dev, use_r15_ft=use_r15_ft):
            return [], None, 0.0, None
        try:
            res = cls.infer_rgb(rgb_u8, qt=qt, tile=512, stride=384)
            pmap = res["mask"]  # [H, W] float32 in [0..1]
            top01 = float(res["top01"])
            p_med = float(res["p_med"])
            h, w = pmap.shape

            # Render RGBA heatmap overlay aligned to page
            vis = np.clip((pmap - max(p_med * 1.15, 0.08)) * 340.0, 0.0, 255.0).astype(np.uint8)
            col_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
            col_rgb = cv2.cvtColor(col_bgr, cv2.COLOR_BGR2RGB)
            alpha = np.clip((vis.astype(np.float32) - 20.0) * 1.4, 0.0, 215.0).astype(np.uint8)
            rgba = np.dstack([col_rgb, alpha])
            fname = f"adcd_{page_num}_{version_tag}.png"
            Image.fromarray(rgba, mode="RGBA").save(out_dir / fname, format="PNG")
            hm_url = f"/files/{application_id}/{fname}"

            # Extract localized tamper regions where probability exceeds adaptive threshold
            thr = max(0.50, min(0.72, float(np.percentile(pmap, 99.2))))
            binary = (pmap >= thr).astype(np.uint8) * 255
            num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            cands = []
            for lbl in range(1, num_lbl):
                lx = int(stats[lbl, cv2.CC_STAT_LEFT])
                ly = int(stats[lbl, cv2.CC_STAT_TOP])
                lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < 120 or lw < 16 or lh < 12:
                    continue
                peak = float(np.max(pmap[ly : ly + lh, lx : lx + lw]))
                if peak >= 0.58 and (peak - p_med) >= 0.25:
                    cands.append((peak, lx, ly, lw, lh))
            cands.sort(key=lambda x: x[0], reverse=True)

            wt_tag = cls._load_stats.get("weights", "ADCD-Net")
            anoms = []
            for idx, (peak, lx, ly, lw, lh) in enumerate(cands[:3]):
                bb = BBox(page=page_num, x0=lx / w, y0=ly / h, x1=(lx + lw) / w, y1=(ly + lh) / h)
                sev = "critical" if peak >= 0.78 else "warn"
                anoms.append(
                    Anomaly(
                        id=f"l2-adcd-p{page_num}-{idx + 1}",
                        layer="L2_VISUAL",
                        severity=sev,
                        title=f"{wt_tag} DCT anomaly {peak * 100:.0f}%",
                        detail=(
                            f"MIT ICCV 2025 {wt_tag} (adaptive 8x8 DCT + content disentanglement) flagged "
                            f"Page {page_num} region (peak={peak * 100:.1f}%, page top0.1%={top01 * 100:.1f}%, median={p_med * 100:.1f}%)."
                        ),
                        bbox=bb,
                    )
                )
            dev_label = f"{cls._device} ({wt_tag})"
            return anoms, hm_url, round(top01, 4), dev_label
        except Exception as exc:
            logger.warning("ADCD-Net inference failed on page %d: %s", page_num, exc)
            return [], None, 0.0, None

    @classmethod
    def infer_rgb(
        cls,
        rgb_u8: np.ndarray,
        qt: Optional[np.ndarray] = None,
        tile: int = 512,
        stride: int = 384,
    ) -> dict:
        import torch

        if not cls.ensure_loaded():
            raise RuntimeError(cls._load_error or "ADCD-Net unavailable")

        qt_arr = _std_qt_for_quality(95) if qt is None else qt.astype(np.int32)
        qt_emb = np.clip(qt_arr, 0, 63)  # FPH Embedding(64, 16)

        h0, w0, _ = rgb_u8.shape
        rgb = rgb_u8
        if max(h0, w0) > 1280:
            sc = 1280.0 / max(h0, w0)
            rgb = cv2.resize(rgb_u8, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape
        pad_h = max(0, tile - h)
        pad_w = max(0, tile - w)
        if pad_h or pad_w:
            rgb_p = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        else:
            rgb_p = rgb
        hp, wp, _ = rgb_p.shape

        ys = list(range(0, max(1, hp - tile + 1), stride))
        if ys[-1] != hp - tile:
            ys.append(hp - tile)
        xs = list(range(0, max(1, wp - tile + 1), stride))
        if xs[-1] != wp - tile:
            xs.append(wp - tile)

        dct_full = _compute_quantized_y_dct(rgb_p, qt_arr)
        ocr_full = _fast_text_mask(rgb_p)

        prob_acc = np.zeros((hp, wp), dtype=np.float32)
        cnt_acc = np.zeros((hp, wp), dtype=np.float32)
        w1 = np.hanning(tile + 2)[1:-1].astype(np.float32) + 0.15
        blend = np.outer(w1, w1).astype(np.float32)

        qt_t = torch.from_numpy(qt_emb).unsqueeze(0).to(cls._device)
        dummy_m = torch.zeros((1, 1, tile, tile), dtype=torch.float32, device=cls._device)

        with torch.inference_mode():
            for y0 in ys:
                for x0 in xs:
                    im_c = rgb_p[y0 : y0 + tile, x0 : x0 + tile].astype(np.float32) / 255.0
                    im_t = torch.from_numpy(np.transpose(im_c, (2, 0, 1))).unsqueeze(0).to(cls._device)
                    dct_t = torch.from_numpy(dct_full[y0 : y0 + tile, x0 : x0 + tile]).unsqueeze(0).long().to(cls._device)
                    ocr_t = torch.from_numpy(ocr_full[y0 : y0 + tile, x0 : x0 + tile].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(cls._device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(cls._device == "cuda")):
                        logits, *_ = cls._model(im_t, dct_t, qt_t, dummy_m, ocr_t, is_train=False)
                    probs = torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()
                    prob_acc[y0 : y0 + tile, x0 : x0 + tile] += probs * blend
                    cnt_acc[y0 : y0 + tile, x0 : x0 + tile] += blend

        pmap = (prob_acc / np.maximum(cnt_acc, 1e-6))[:h, :w]
        flat = pmap.reshape(-1)
        top01 = float(np.mean(np.partition(flat, -max(1, len(flat) // 1000))[-max(1, len(flat) // 1000) :]))
        top1 = float(np.mean(np.partition(flat, -max(1, len(flat) // 100))[-max(1, len(flat) // 100) :]))
        p_med = float(np.median(flat))
        p_mean = float(np.mean(flat))
        frac90 = float(np.mean(flat >= 0.90))
        # Balanced discrimination score combining peak localization + contrast against page median
        score_raw = float(0.55 * top01 + 0.35 * top1 + 0.10 * frac90 - 0.50 * p_med)
        return {
            "score_raw": score_raw,
            "top01": top01,
            "top1": top1,
            "p_med": p_med,
            "p_mean": p_mean,
            "frac90": frac90,
            "mask": pmap,
        }

    @classmethod
    def infer_path(cls, path: Path) -> dict:
        from get_qt import get_luma_qt_8x8  # type: ignore

        cls.ensure_loaded()
        qt = None
        try:
            qt = get_luma_qt_8x8(str(path))
        except Exception:
            qt = None
        rgb = np.array(Image.open(path).convert("RGB"))
        return cls.infer_rgb(rgb, qt=qt)
