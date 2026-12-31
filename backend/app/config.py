"""Environment-driven configuration for StatementGuard.

All GPU/VLM/LLM integrations default to clean offline CPU fallbacks so
self-hosters and CI can run the full pipeline with zero API keys.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "StatementGuard"
    samples_dir: Path = BACKEND_DIR / "samples"
    artifacts_dir: Path = BACKEND_DIR / ".artifacts"
    render_dpi: int = 150
    default_monthly_debt_service: Decimal = Decimal("4500.00")

    # Optional L2 Visual VLM plugin (vankey/DocShield-0.8B, Apache-2.0)
    enable_docshield: bool = False
    docshield_model_id: str = "vankey/DocShield-0.8B"
    docshield_device: Literal["auto", "cuda", "cpu"] = "auto"
    docshield_max_new_tokens: int = 384

    # Optional L2 DCT Forgery Segmenter (MIT ICCV 2025 ADCD-Net)
    enable_adcd: bool = False
    adcd_device: Literal["auto", "cuda", "cpu"] = "auto"
    adcd_use_r15_ft: bool = True

    # Optional L2 Fast 10ch Pixel Segmenter (Apache-2.0 ForensicUNetR34 R14b/R14c)
    enable_r14b: bool = False
    r14b_device: Literal["auto", "cuda", "cpu"] = "auto"
    r14_use_r14c_ft: bool = True

    # Optional Extraction / OCR adapters (permissive open-source + optional cloud VLM)
    enable_docling: bool = False
    ocr_engine: Literal["rapidocr", "granite_docling", "paddleocr_vl", "lightonocr", "vlm"] = "rapidocr"
    ocr_device: Literal["auto", "cuda", "cpu"] = "auto"
    paddleocr_vl_model_id: str = "PaddlePaddle/PaddleOCR-VL"
    lightonocr_model_id: str = "lightonai/LightOnOCR-2-1B"

    # Optional cloud VLM/LLM APIs (disabled by default for zero-key offline runs)
    vlm_provider: Literal["none", "gemini", "openai"] = "none"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = ""  # Optional local Ollama/vLLM OpenAI-compatible URL for 100% open-source drafting
    whatsapp_llm_provider: Literal["none", "pydantic_ai", "gemini", "openai"] = "none"
    whatsapp_model_name: str = ""

    # CORS origins for local Next.js workbench + hosted Cloudflare Pages / Vercel frontends
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
    ]
    cors_origin_regex: str = r"^https://.*\.(pages\.dev|vercel\.app|trycloudflare\.com)$"


settings = Settings()
