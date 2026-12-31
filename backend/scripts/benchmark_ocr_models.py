"""Head-to-head RTX 4060 benchmark of all listed open-source OCR/document models.

Compares on Preset C (``preset_c_photo_splice.jpg``):
  1. RapidOCR (ONNX, zero-binary)
  2. Docling (MIT, TableFormer + Layout Heron) on Preset A P1
  3. ibm-granite/granite-docling-258M (Apache-2.0, CUDA bf16)
  4. PaddlePaddle/PaddleOCR-VL (Apache-2.0, CUDA bf16)
  5. lightonai/LightOnOCR-2-1B (Apache-2.0, CUDA bf16)

Saves exact timings, VRAM, and sample extracted text to ``backend/models/ocr_benchmark.json``.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import pypdfium2 as pdfium
import torch
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BACKEND_DIR / "samples"
OUT_PATH = BACKEND_DIR / "models" / "ocr_benchmark.json"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def bench_hf_vlm(repo_id: str, prompt_text: str, img: Image.Image) -> dict:
    _clear_cuda()
    t0 = time.perf_counter()
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        small = img.copy()
        if max(small.size) > 1024:
            small.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

        proc = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            repo_id, dtype=torch.bfloat16, trust_remote_code=True
        ).to("cuda").eval()
        load_s = round(time.perf_counter() - t0, 1)

        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
        txt = proc.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = proc(text=txt, images=[small], return_tensors="pt").to("cuda")
        t1 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=220, do_sample=False)
        gen_s = round(time.perf_counter() - t1, 1)
        dec = proc.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()
        vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 0)
        has_target = ("65,065.45" in dec) or ("12,945.15" in dec) or ("42,850.00" in dec)
        del model, proc
        _clear_cuda()
        return {
            "model": repo_id,
            "status": "ok",
            "load_seconds": load_s,
            "infer_seconds": gen_s,
            "peak_vram_mb": vram_mb,
            "found_spliced_figures": has_target,
            "excerpt": dec[:240],
        }
    except Exception as exc:
        _clear_cuda()
        return {"model": repo_id, "status": "error", "error": str(exc)[:220]}


def bench_rapidocr(img_path: Path) -> dict:
    from rapidocr_onnxruntime import RapidOCR

    t0 = time.perf_counter()
    ocr = RapidOCR()
    res, _ = ocr(str(img_path))
    elapsed = round(time.perf_counter() - t0, 2)
    joined = " ".join(str(r[1]) for r in (res or []))
    has_target = ("65,065.45" in joined) and ("12,945.15" in joined)
    return {
        "model": "RapidOCR (ONNX CPU)",
        "status": "ok",
        "load_seconds": 0.0,
        "infer_seconds": elapsed,
        "peak_vram_mb": 0,
        "found_spliced_figures": has_target,
        "tokens": len(res or []),
    }


def bench_docling(pdf_path: Path) -> dict:
    t0 = time.perf_counter()
    try:
        from docling.document_converter import DocumentConverter

        conv = DocumentConverter()
        res = conv.convert(str(pdf_path))
        tables = len(getattr(res.document, "tables", []))
        md = res.document.export_to_markdown()
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "model": "Docling (TableFormer+Heron)",
            "status": "ok",
            "infer_seconds": elapsed,
            "tables_found": tables,
            "found_clean_balance": "42,850.00" in md,
            "excerpt": md[:240],
        }
    except Exception as exc:
        return {"model": "Docling (TableFormer+Heron)", "status": "error", "error": str(exc)[:220]}


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    img_c_path = SAMPLES_DIR / "preset_c_photo_splice.jpg"
    img_c = Image.open(img_c_path).convert("RGB")

    # Save 1-page PDF copy for Docling quick bench
    results = []
    print("1) RapidOCR...", flush=True)
    results.append(bench_rapidocr(img_c_path))
    print("2) Docling (on Preset D Page 2 PDF)...", flush=True)
    results.append(bench_docling(SAMPLES_DIR / "preset_d_missing_page2.pdf"))
    print("3) granite-docling-258M...", flush=True)
    results.append(bench_hf_vlm("ibm-granite/granite-docling-258M", "Convert this page to structured text.", img_c))
    print("4) PaddleOCR-VL...", flush=True)
    results.append(bench_hf_vlm("PaddlePaddle/PaddleOCR-VL", "OCR:", img_c))
    print("5) LightOnOCR-2-1B...", flush=True)
    results.append(bench_hf_vlm("lightonai/LightOnOCR-2-1B", "Extract all text from this document.", img_c))

    OUT_PATH.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
