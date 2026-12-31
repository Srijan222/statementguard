"""Opt-in ForensicUNetR34 (10ch RGB+SRM+ELA+RelSRM_Z+DCT8_AC) pixel forgery segmenter.

Apache-2.0 locally trained segmenter (`R14b` base and `R14c` fine-tuned on TDoc-2.8M +
KORIE + RealText-V1). Runs ~3.8x faster than ADCD-Net with zero external dependencies
beyond PyTorch, OpenCV, NumPy, and torchvision.

Activated strictly via ``ENABLE_R14B=true`` in ``config.py``.
"""

from __future__ import annotations

import io
import logging
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
R14B_CKPT = MODELS_DIR / "round14b_unet_r34_fixed.pt"
R14C_CKPT = MODELS_DIR / "round14c_unet_r34_ft.pt"
WIN_SIZE = 384

# Standard 5x5 SRM high-pass kernels matching training feature extractor
_SRM_KERNELS = [
    np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    )
    / 12.0,
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    / 4.0,
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, -4, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    / 4.0,
]


def _ela_channel(rgb_u8: np.ndarray, quality: int, scale: float = 12.0) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    recomp = np.array(Image.open(buf).convert("RGB"))
    diff = np.mean(np.abs(rgb_u8.astype(np.float32) - recomp.astype(np.float32)), axis=2)
    return np.clip(diff * scale / 255.0, 0.0, 1.0).astype(np.float32)


def build_10ch_tensor(rgb_u8: np.ndarray) -> np.ndarray:
    """Build [10, H, W] float32 input matching R14b/R14c training exactly."""
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    srm_ch = []
    for k in _SRM_KERNELS:
        resp = np.abs(cv2.filter2D(gray, cv2.CV_32F, k))
        srm_ch.append(np.clip(resp * 10.0, 0.0, 1.0))
    srm_stack = np.stack(srm_ch, axis=0)  # [3, H, W]

    ela90 = _ela_channel(rgb_u8, 90, scale=14.0)
    ela75 = _ela_channel(rgb_u8, 75, scale=9.0)

    srm_mag = np.mean(srm_stack, axis=0)
    loc_mean = cv2.GaussianBlur(srm_mag, (0, 0), sigmaX=14.0)
    loc_sq = cv2.GaussianBlur(srm_mag * srm_mag, (0, 0), sigmaX=14.0)
    loc_std = np.sqrt(np.maximum(loc_sq - loc_mean * loc_mean, 1e-6))
    rel_z = (np.clip((srm_mag - loc_mean) / (loc_std + 0.015), -4.0, 4.0) + 4.0) / 8.0

    h, w = gray.shape
    ph, pw = (h // 8) * 8, (w // 8) * 8
    dct_map = np.zeros((h, w), dtype=np.float32)
    if ph >= 8 and pw >= 8:
        crop = gray[:ph, :pw].reshape(ph // 8, 8, pw // 8, 8).transpose(0, 2, 1, 3)
        spec = np.abs(np.fft.rfft2(crop - crop.mean(axis=(2, 3), keepdims=True)))
        hf_energy = np.log1p(spec[:, :, 3:, 2:].mean(axis=(2, 3)) * 8.0)
        hf_norm = np.clip(hf_energy / (float(np.percentile(hf_energy, 99.0)) + 1e-4), 0.0, 1.0)
        dct_map[:ph, :pw] = cv2.resize(hf_norm.astype(np.float32), (pw, ph), interpolation=cv2.INTER_NEAREST)

    return np.concatenate(
        [
            np.transpose(rgb_f, (2, 0, 1)),
            srm_stack,
            ela90[None],
            ela75[None],
            rel_z[None].astype(np.float32),
            dct_map[None].astype(np.float32),
        ],
        axis=0,
    ).astype(np.float32)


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


class _ForensicUNetR34(nn.Module):
    def __init__(self, in_freq_ch: int = 7) -> None:
        super().__init__()
        from torchvision.models import resnet34

        rn = resnet34(weights=None)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu)
        self.pool = rn.maxpool
        self.enc1 = rn.layer1
        self.enc2 = rn.layer2
        self.enc3 = rn.layer3
        self.enc4 = rn.layer4

        self.f_stem = _ConvBlock(in_freq_ch, 32)
        self.f_d1 = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(32, 48))
        self.f_d2 = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(48, 64))
        self.f_d3 = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(64, 96))
        self.f_d4 = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(96, 128))

        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = nn.Sequential(_SEFusion(640), _ConvBlock(640, 256))
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = nn.Sequential(_SEFusion(352), _ConvBlock(352, 128))
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = nn.Sequential(_SEFusion(192), _ConvBlock(192, 64))
        self.up1 = nn.ConvTranspose2d(64, 48, 2, stride=2)
        self.dec0 = nn.Sequential(_SEFusion(160), _ConvBlock(160, 48))
        self.up0 = nn.ConvTranspose2d(48, 32, 2, stride=2)
        self.final = nn.Sequential(_SEFusion(64), _ConvBlock(64, 32), nn.Conv2d(32, 1, 1))
        self.aux_head = nn.Conv2d(64, 1, 1)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = (x[:, :3] - self.mean) / self.std
        frq = x[:, 3:]
        e0 = self.stem(rgb)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        f0 = self.f_stem(frq)
        f1 = self.f_d1(f0)
        f2 = self.f_d2(f1)
        f3 = self.f_d3(f2)
        f4 = self.f_d4(f3)

        d3 = self.dec3(torch.cat([self.up4(e4), e3, f4], dim=1))
        d2 = self.dec2(torch.cat([self.up3(d3), e2, f3], dim=1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1, f2], dim=1))
        d0 = self.dec0(torch.cat([self.up1(d1), e0, f1], dim=1))
        out = self.final(torch.cat([self.up0(d0), f0], dim=1))
        return out, self.aux_head(d1)


class R14UNetAdapter:
    _lock = threading.Lock()
    _model = None
    _device = "cpu"
    _loaded_tag = ""
    _load_error: Optional[str] = None

    @classmethod
    def weights_cached(cls) -> bool:
        return R14C_CKPT.is_file() or R14B_CKPT.is_file()

    @classmethod
    def _pick_ckpt(cls, use_r14c_ft: bool) -> tuple[Optional[Path], str]:
        if use_r14c_ft and R14C_CKPT.is_file():
            return R14C_CKPT, "UNetR34-R14c"
        if R14B_CKPT.is_file():
            return R14B_CKPT, "UNetR34-R14b"
        return None, ""

    @classmethod
    def ensure_loaded(cls, device_pref: str = "auto", use_r14c_ft: bool = True) -> bool:
        ckpt, tag = cls._pick_ckpt(use_r14c_ft)
        if ckpt is None:
            cls._load_error = "No round14b/round14c checkpoint found in backend/models/"
            return False
        if cls._model is not None and cls._loaded_tag == tag:
            return True
        with cls._lock:
            if cls._model is not None and cls._loaded_tag == tag:
                return True
            try:
                want_cuda = device_pref in ("auto", "cuda") and torch.cuda.is_available()
                dev = "cuda" if want_cuda else "cpu"
                model = _ForensicUNetR34(in_freq_ch=7)
                sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
                model.load_state_dict(sd, strict=True)
                model.to(dev).eval()
                cls._model = model
                cls._device = dev
                cls._loaded_tag = tag
                cls._load_error = None
                logger.info("Loaded %s from %s on %s", tag, ckpt.name, dev)
                return True
            except Exception as exc:
                cls._load_error = str(exc)
                logger.warning("R14 UNet load failed: %s", exc)
                return False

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
        use_r14c_ft: bool = True,
        win: int = WIN_SIZE,
        stride: int = 288,
    ) -> tuple[list, Optional[str], float, Optional[str]]:
        from app.schemas import Anomaly, BBox

        if not cls.ensure_loaded(device_pref=device_pref, use_r14c_ft=use_r14c_ft):
            return [], None, 0.0, None

        try:
            h0, w0, _ = rgb_u8.shape
            rgb = rgb_u8
            if max(h0, w0) > 1280:
                sc = 1280.0 / max(h0, w0)
                rgb = cv2.resize(rgb_u8, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
            h, w, _ = rgb.shape
            pad_h, pad_w = max(0, win - h), max(0, win - w)
            rgb_p = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101) if (pad_h or pad_w) else rgb
            hp, wp, _ = rgb_p.shape

            ys = list(range(0, max(1, hp - win + 1), stride))
            if ys[-1] != hp - win:
                ys.append(hp - win)
            xs = list(range(0, max(1, wp - win + 1), stride))
            if xs[-1] != wp - win:
                xs.append(wp - win)

            ten_full = build_10ch_tensor(rgb_p)
            prob_acc = np.zeros((hp, wp), dtype=np.float32)
            cnt_acc = np.zeros((hp, wp), dtype=np.float32)
            w1 = np.hanning(win + 2)[1:-1].astype(np.float32) + 0.15
            blend = np.outer(w1, w1).astype(np.float32)

            crops, coords = [], []
            for y0 in ys:
                for x0 in xs:
                    crops.append(ten_full[:, y0 : y0 + win, x0 : x0 + win])
                    coords.append((y0, x0))

            with torch.inference_mode():
                for i in range(0, len(crops), 8):
                    bx = torch.from_numpy(np.stack(crops[i : i + 8])).to(cls._device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(cls._device == "cuda")):
                        lg, _ = cls._model(bx)
                    pr = torch.sigmoid(lg.float()).squeeze(1).cpu().numpy()
                    for pk, (y0, x0) in zip(pr, coords[i : i + 8]):
                        prob_acc[y0 : y0 + win, x0 : x0 + win] += pk * blend
                        cnt_acc[y0 : y0 + win, x0 : x0 + win] += blend

            pmap = (prob_acc / np.maximum(cnt_acc, 1e-6))[:h, :w]
            p_med = float(np.median(pmap))
            flat = pmap.reshape(-1)
            k = max(12, min(400, int(len(flat) * 0.0025)))
            topk = float(np.mean(np.partition(flat, -k)[-k:]))
            doc_score = round(0.65 * topk + 0.35 * float(np.percentile(flat, 99.7)), 4)

            vis = np.clip((pmap - max(p_med * 1.25, 0.06)) * 340.0, 0.0, 255.0).astype(np.uint8)
            col_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_PLASMA)
            col_rgb = cv2.cvtColor(col_bgr, cv2.COLOR_BGR2RGB)
            alpha = np.clip((vis.astype(np.float32) - 18.0) * 1.45, 0.0, 215.0).astype(np.uint8)
            rgba = np.dstack([col_rgb, alpha])
            fname = f"unet_{page_num}_{version_tag}.png"
            Image.fromarray(rgba, mode="RGBA").save(out_dir / fname, format="PNG")
            hm_url = f"/files/{application_id}/{fname}"

            thr = max(0.45, min(0.75, float(np.percentile(pmap, 99.2))))
            binary = (pmap >= thr).astype(np.uint8) * 255
            num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            cands = []
            for lbl in range(1, num_lbl):
                lx = int(stats[lbl, cv2.CC_STAT_LEFT])
                ly = int(stats[lbl, cv2.CC_STAT_TOP])
                lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < 90 or lw < 14 or lh < 10:
                    continue
                peak = float(np.max(pmap[ly : ly + lh, lx : lx + lw]))
                if peak >= 0.50 and (peak - p_med) >= 0.25:
                    cands.append((peak, lx, ly, lw, lh))
            cands.sort(key=lambda x: x[0], reverse=True)

            anoms = []
            for idx, (peak, lx, ly, lw, lh) in enumerate(cands[:3]):
                bb = BBox(page=page_num, x0=lx / w, y0=ly / h, x1=(lx + lw) / w, y1=(ly + lh) / h)
                sev = "critical" if peak >= 0.72 else "warn"
                anoms.append(
                    Anomaly(
                        id=f"l2-unet-p{page_num}-{idx + 1}",
                        layer="L2_VISUAL",
                        severity=sev,
                        title=f"{cls._loaded_tag} pixel anomaly {peak * 100:.0f}%",
                        detail=(
                            f"Apache-2.0 {cls._loaded_tag} (10ch RGB+SRM+ELA+RelSRM_Z+DCT8_AC) flagged "
                            f"Page {page_num} region (peak={peak * 100:.1f}%, doc_score={doc_score * 100:.1f}%, median={p_med * 100:.1f}%)."
                        ),
                        bbox=bb,
                    )
                )
            return anoms, hm_url, doc_score, f"{cls._device} ({cls._loaded_tag})"
        except Exception as exc:
            logger.warning("R14 UNet inference failed on page %d: %s", page_num, exc)
            return [], None, 0.0, None
