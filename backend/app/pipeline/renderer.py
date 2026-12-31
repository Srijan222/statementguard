"""Unified 150 DPI page renderer using pypdfium2 (Apache 2.0 / BSD-3) & Pillow.

Renders both PDFs and raster images to top-left PNGs sharing one normalized
``[0..1]`` coordinate system across backend forensics and React canvas overlays.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps


@dataclass
class RenderedPage:
    page: int  # 1-indexed
    width: int
    height: int
    png_path: Path
    image_url: str
    rgb_image: Image.Image


def is_pdf_bytes(data: bytes, filename: str = "") -> bool:
    if data[:5] == b"%PDF-":
        return True
    if b"%PDF-" in data[:1024]:
        return True
    return filename.lower().endswith(".pdf")


def render_document(
    data: bytes,
    file_type: str,
    application_id: str,
    out_dir: Path,
    dpi: int = 150,
    version_tag: str = "v1",
) -> list[RenderedPage]:
    """Render all PDF pages (or normalized raster image) to PNGs in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[RenderedPage] = []

    if file_type == "pdf":
        doc = pdfium.PdfDocument(data)
        try:
            scale = dpi / 72.0
            for idx in range(len(doc)):
                page_obj = doc[idx]
                bitmap = page_obj.render(scale=scale)
                pil_img = bitmap.to_pil().convert("RGB")
                page_num = idx + 1
                fname = f"page_{page_num}_{version_tag}.png"
                fpath = out_dir / fname
                pil_img.save(fpath, format="PNG")
                rendered.append(
                    RenderedPage(
                        page=page_num,
                        width=pil_img.width,
                        height=pil_img.height,
                        png_path=fpath,
                        image_url=f"/files/{application_id}/{fname}",
                        rgb_image=pil_img,
                    )
                )
        finally:
            doc.close()
    else:
        pil_img = Image.open(io.BytesIO(data))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        fname = f"page_1_{version_tag}.png"
        fpath = out_dir / fname
        pil_img.save(fpath, format="PNG")
        rendered.append(
            RenderedPage(
                page=1,
                width=pil_img.width,
                height=pil_img.height,
                png_path=fpath,
                image_url=f"/files/{application_id}/{fname}",
                rgb_image=pil_img,
            )
        )

    return rendered
