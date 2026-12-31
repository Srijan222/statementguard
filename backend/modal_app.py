"""StatementGuard — Serverless T4 GPU Deployment on Modal (Permissive Apache-2.0 / MIT only).

Ships ONLY the tiny runtime (~86 MB uploaded from local machine):
  - backend/app/ (~0.85 MB)
  - backend/samples/ (~0.87 MB, zero PII synthetic presets A-D + L4/CM fixtures)
  - backend/models/round3_model.pt (84.7 MB, Apache-2.0 ForensicDualNet v5-R3)
  - backend/models/rounds_log.json (0.1 MB)
  - BENCHMARK_RESULTS.md (<35 KB, metadata only)

Explicitly EXCLUDES backend/benchmarks/ (>12 GB), unused checkpoints, and all
CC BY-NC-SA 4.0 AIForge-Doc-v2 research weights (round17-round22).

Deploy:
    python -m modal deploy backend/modal_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent

app = modal.App("statement-guard-api")

# Build PyTorch CUDA + Python runtime inside Modal's datacenter (zero local upload for wheels!)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "libgl1", "libgomp1")
    .pip_install(
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.32.0",
        "pydantic>=2.9.0",
        "pydantic-settings>=2.6.0",
        "python-multipart>=0.0.12",
        "pikepdf>=9.4.0",
        "pdfplumber>=0.11.4",
        "pypdfium2>=4.30.0",
        "reportlab>=4.2.5",
        "pillow>=11.0.0",
        "opencv-python-headless>=4.10.0",
        "numpy>=1.26.4,<2.3",
        "scipy>=1.13.0",
        "langgraph>=0.2.50",
        "rapidocr-onnxruntime>=1.4.0",
        "pydantic-ai-slim>=0.0.18",
        "torch>=2.5.0",
        "torchvision>=0.20.0",
    )
    .env(
        {
            "ENABLE_DOCSHIELD": "false",
            "ENABLE_ADCD": "false",
            "ENABLE_R14B": "false",
            "ENABLE_DOCLING": "false",
            "OCR_ENGINE": "rapidocr",
            "VLM_PROVIDER": "none",
            "WHATSAPP_LLM_PROVIDER": "none",
            "PYTHONPATH": "/root/backend",
        }
    )
    .add_local_dir(
        str(BACKEND_DIR / "app"),
        remote_path="/root/backend/app",
        ignore=["__pycache__", "*.pyc", ".DS_Store"],
    )
    .add_local_dir(
        str(BACKEND_DIR / "samples"),
        remote_path="/root/backend/samples",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_file(
        str(BACKEND_DIR / "models" / "round3_model.pt"),
        remote_path="/root/backend/models/round3_model.pt",
    )
    .add_local_file(
        str(BACKEND_DIR / "models" / "rounds_log.json"),
        remote_path="/root/backend/models/rounds_log.json",
    )
    .add_local_file(
        str(REPO_ROOT / "BENCHMARK_RESULTS.md"),
        remote_path="/root/BENCHMARK_RESULTS.md",
    )
)


@app.function(
    image=image,
    gpu="T4",
    cpu=2.0,
    memory=4096,
    timeout=300,
    min_containers=0,
    max_containers=1,  # Keeps Preset D in-memory stip state consistent on one warm container
    scaledown_window=60,  # Sleeps to $0/hr just 60s after last active request for minimum cost
)
@modal.asgi_app()
def fastapi_app():
    if "/root/backend" not in sys.path:
        sys.path.insert(0, "/root/backend")
    from app.main import app as sg_app

    return sg_app
