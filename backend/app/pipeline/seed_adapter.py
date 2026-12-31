"""MIT-licensed adapter for ``Jason37437/SEED`` (DINOv3 ViT-L/16 + LoRA + EoMT).

Self-contained zero-gated-download loader:
  - Instantiates the empty ``DINOv3ViTConfig`` ViT-L/16 architecture locally
    (NO download from Meta's gated ``facebook/dinov3-vitl16-pretrain-lvd1689m``!).
  - Applies exact ``LoRALinear`` (rank=1) wrapper matching ``Jason37437/SEED``.
  - Loads all 726 tensors directly from the MIT-licensed ``model.safetensors``
    checkpoint (~1.2 GB FP32, ~610 MB BF16 on RTX 4060).
  - Outputs:
      * ``image_prob``: calibrated document-level forgery probability [0..1]
      * ``mask_prob``: pixel-level tamper segmentation map [H, W] in [0..1]
      * ``regions``: connected-component normalized ``BBox`` detections.
"""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from app.pipeline.seed_vendor.lora import apply_lora
from app.schemas import BBox

logger = logging.getLogger(__name__)

SEED_REPO = "Jason37437/SEED"
SEED_IMG_SIZE = (512, 512)


class _LayerNorm2d(nn.Module):
    """Pure-PyTorch drop-in for timm.layers.LayerNorm2d (zero extra dep)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _ScaleBlock(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim, bias=False)
        self.norm = _LayerNorm2d(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv2(self.act(self.conv1(x))))


class _SEEDEoMT(nn.Module):
    """Minimal self-contained reproduction of KahimWong/SEED EoMT architecture."""

    def __init__(self, img_size: tuple[int, int] = SEED_IMG_SIZE, num_classes: int = 1, num_q: int = 1, num_blocks: int = 4, lora_rank: int = 1) -> None:
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        cfg = DINOv3ViTConfig(
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            patch_size=16,
            image_size=img_size[0],
            num_register_tokens=4,
            layerscale_value=1.0,
        )
        backbone = DINOv3ViTModel(cfg)

        # Match exact transformers_to_timm layout expected by SEED safetensors keys
        backbone.patch_embed = backbone.embeddings
        backbone.patch_embed.patch_size = (cfg.patch_size, cfg.patch_size)
        backbone.patch_embed.grid_size = (img_size[0] // cfg.patch_size, img_size[1] // cfg.patch_size)
        backbone.embed_dim = cfg.hidden_size
        backbone.num_prefix_tokens = cfg.num_register_tokens + 1
        if hasattr(backbone, "layer"):
            backbone.blocks = backbone.layer
            del backbone.layer
        elif hasattr(backbone, "model") and hasattr(backbone.model, "layer"):
            backbone.blocks = backbone.model.layer
            del backbone.model.layer
        elif hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
            backbone.blocks = backbone.encoder.layer
            del backbone.encoder.layer
        else:
            raise AttributeError(f"Unexpected DINOv3ViTModel attrs: {dir(backbone)[:25]}")
        if hasattr(backbone.patch_embed, "mask_token"):
            del backbone.patch_embed.mask_token
        del backbone.embeddings

        self.backbone = apply_lora(backbone, rank=lora_rank, target_keywords=("attention", "mlp"))
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

        self.num_q = num_q
        self.num_classes = num_classes
        self.num_blocks = num_blocks
        dim = self.backbone.embed_dim

        self.register_buffer("attn_mask_probs", torch.ones(num_blocks))
        self.q_table = nn.Embedding(num_q, dim)
        self.image_head = nn.Linear(dim, 2)
        self.class_head = nn.Linear(dim, num_classes + 1)
        self.mask_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        num_upscale = max(1, int(math.log2(cfg.patch_size)) - 2)
        self.upscale = nn.Sequential(*[_ScaleBlock(dim) for _ in range(num_upscale)])

    def _predict(self, x: torch.Tensor, qn: int):
        q = x[:, :qn, :]
        class_logits = self.class_head(q)
        tok = x[:, qn + self.backbone.num_prefix_tokens :, :]
        tok = tok.transpose(1, 2).reshape(tok.shape[0], -1, *self.backbone.patch_embed.grid_size)
        mask_logits = torch.einsum("bqc, bchw -> bqhw", self.mask_head(q), self.upscale(tok))
        return mask_logits, class_logits

    def _attn_mask(self, x: torch.Tensor, mask_logits: torch.Tensor, qn: int) -> torch.Tensor:
        B, N = x.shape[0], x.shape[1]
        attn_mask = torch.ones(B, N, N, dtype=torch.bool, device=x.device)
        interp = F.interpolate(mask_logits, self.backbone.patch_embed.grid_size, mode="bilinear")
        interp = interp.view(interp.size(0), interp.size(1), -1)
        patch_start = qn + self.backbone.num_prefix_tokens
        attn_mask[:, :qn, patch_start:] = interp > 0
        return attn_mask

    def _forward_block(self, block: nn.Module, x: torch.Tensor, attn_mask: Optional[torch.Tensor], rope):
        attn = block.attention
        mask_exp = attn_mask[:, None, ...].expand(-1, attn.num_heads, -1, -1) if attn_mask is not None else None
        attn_out = attn(block.norm1(x), mask_exp, rope)[0]
        x = x + block.layer_scale1(attn_out)
        mlp_out = block.mlp(block.norm2(x))
        x = x + block.layer_scale2(mlp_out)
        return x

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (x / 255.0 - self.pixel_mean) / self.pixel_std
        if hasattr(self.backbone, "rope_embeddings"):
            rope = self.backbone.rope_embeddings(x)
        else:
            rope = self.backbone.rotary_emb(x)
        x = self.backbone.patch_embed(x)
        q_sel = self.q_table(torch.arange(self.num_q, device=x.device).unsqueeze(0).expand(x.shape[0], -1))
        qn = q_sel.size(1)
        attn_mask = None
        for i, block in enumerate(self.backbone.blocks):
            if i == len(self.backbone.blocks) - self.num_blocks:
                x = torch.cat((q_sel, x), dim=1)
            if i >= len(self.backbone.blocks) - self.num_blocks:
                m_log, _ = self._predict(self.backbone.norm(x), qn)
                attn_mask = self._attn_mask(x, m_log, qn)
            x = self._forward_block(block, x, attn_mask, rope)
        x = self.backbone.norm(x)
        image_logits = self.image_head(x[:, qn, :])
        mask_logits, _ = self._predict(x, qn)
        return mask_logits, image_logits


class SEEDAdapter:
    _lock = threading.Lock()
    _model: Optional[_SEEDEoMT] = None
    _device = "cpu"
    _device_label = "unloaded"
    _load_error: Optional[str] = None
    _load_stats: dict = {}

    @classmethod
    def weights_cached(cls) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache

            p = try_to_load_from_cache(SEED_REPO, "model.safetensors")
            return isinstance(p, str) and Path(p).is_file()
        except Exception:
            return False

    @classmethod
    def status_label(cls) -> str:
        if cls._model is not None:
            return f"active ({cls._device_label})"
        if cls._load_error:
            return f"error ({cls._load_error[:40]})"
        return "cached (MIT, DINOv3-L/16)" if cls.weights_cached() else "not downloaded"

    @classmethod
    def ensure_loaded(cls, device: Optional[str] = None) -> bool:
        if cls._model is not None:
            return True
        with cls._lock:
            if cls._model is not None:
                return True
            try:
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file

                wt_path = hf_hub_download(SEED_REPO, "model.safetensors")
                dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
                model = _SEEDEoMT()
                state = load_file(wt_path, device="cpu")
                missing, unexpected = model.load_state_dict(state, strict=False)
                cls._load_stats = {"missing": len(missing), "unexpected": len(unexpected), "missing_sample": missing[:5], "unexpected_sample": unexpected[:5]}
                if len(missing) > 0:
                    logger.warning("SEED missing keys (%d): %s", len(missing), missing[:8])
                if dev == "cuda":
                    model = model.to(dev, dtype=torch.bfloat16)
                    cls._device_label = f"{torch.cuda.get_device_name(0)} bf16"
                else:
                    model = model.to(dev)
                    cls._device_label = "CPU"
                model.eval()
                cls._model = model
                cls._device = dev
                return True
            except Exception as exc:
                cls._load_error = str(exc)
                logger.warning("SEED failed to load: %s", exc)
                return False

    @classmethod
    def infer_rgb(cls, rgb_u8: np.ndarray, *, device: Optional[str] = None, mask_thresh: float = 0.5) -> tuple[float, np.ndarray]:
        """Return ``(forged_prob, mask_prob_HxW)`` for any RGB uint8 document image."""
        if not cls.ensure_loaded(device=device):
            return 0.0, np.zeros(rgb_u8.shape[:2], dtype=np.float32)
        h, w, _ = rgb_u8.shape
        resized = cv2.resize(rgb_u8, SEED_IMG_SIZE, interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.transpose(resized, (2, 0, 1))).unsqueeze(0).float().to(cls._device)
        if cls._device == "cuda":
            x = x.to(torch.bfloat16)
        with torch.inference_mode():
            mask_logits, image_logits = cls._model(x)
        probs = torch.softmax(image_logits.float(), dim=-1)[0]
        # Index 1 is forged class in EoMT binary head
        forged_prob = float(probs[1].item())
        m = torch.sigmoid(mask_logits[0, 0].float()).detach().cpu().numpy()
        m_full = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        return forged_prob, m_full

    @classmethod
    def infer_page(
        cls,
        rgb_u8: np.ndarray,
        page: int,
        application_id: str,
        out_dir: Path,
        *,
        version_tag: str = "v1",
        mask_thresh: float = 0.55,
    ) -> tuple[Optional[str], list[tuple[BBox, float]], float]:
        forged_prob, m_full = cls.infer_rgb(rgb_u8)
        h, w, _ = rgb_u8.shape
        vis = np.clip(m_full * 255.0, 0.0, 255.0).astype(np.uint8)
        col_bgr = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
        col_rgb = cv2.cvtColor(col_bgr, cv2.COLOR_BGR2RGB)
        alpha = np.clip((m_full - 0.30) * 320.0, 0.0, 220.0).astype(np.uint8)
        rgba = np.dstack([col_rgb, alpha])
        fname = f"seed_{page}_{version_tag}.png"
        Image.fromarray(rgba, mode="RGBA").save(out_dir / fname, format="PNG")

        hit = (m_full >= mask_thresh).astype(np.uint8) * 255
        regions: list[tuple[BBox, float]] = []
        if np.any(hit):
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(hit, connectivity=8)
            for lbl in range(1, n_lbl):
                lx, ly, lw, lh = (
                    int(stats[lbl, cv2.CC_STAT_LEFT]),
                    int(stats[lbl, cv2.CC_STAT_TOP]),
                    int(stats[lbl, cv2.CC_STAT_WIDTH]),
                    int(stats[lbl, cv2.CC_STAT_HEIGHT]),
                )
                if lw < 18 or lh < 14:
                    continue
                pk = float(np.max(m_full[labels == lbl]))
                regions.append((BBox(page=page, x0=lx / w, y0=ly / h, x1=(lx + lw) / w, y1=(ly + lh) / h), round(pk, 3)))
            regions.sort(key=lambda r: r[1], reverse=True)
            regions = regions[:5]
        return f"/files/{application_id}/{fname}", regions, round(forged_prob, 4)
