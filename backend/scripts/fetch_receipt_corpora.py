"""Download ungated large receipt/document tampering corpora + MIT ADCD-Net weights.

Disk-safe downloader (checks free disk before each repo, uses local_dir without
duplicating HF cache blobs when possible, prints exact counts & sizes).

Datasets (all ungated, NO auth bypass):
  1. tls8012/receipt_forgery_dataset (research-only; 100% disjoint KORIE Korean receipts)
     - 900 tampered thermal/photo receipts (v1 clumsy, v2 blended, v3 glyph-composed) + pixel masks
     - 220 compression-matched JPEG controls + 297 KORIE originals
     - 200 gpt-image-2 AI-edited receipts (edit_low, edit_medium)
  2. Jason37437/Doc-Protocol-Data (research-only; 8,658 cross-domain 512x512 patches)
     - T-SROIE (1,579), OSTF (3,046), TPIC-13 (589), RTM (3,444)
     - STRICT ZERO-LEAKAGE: audit IDs/hashes vs Find-It-Again test/practice before training!
  3. kriyam-ai/kriyam-tamperflow (CC-BY-NC-4.0; Indian docs, C0 pristine + annotations)
     - 1,050 documents (700 tampered / 350 authentic)
  4. tls8012/adcd_tuned (MIT license; ICCV 2025 ADCD-Net + DocRes backbone + receipt clf)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
MODELS = ROOT / "models"


def free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def dir_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024**2)


def main() -> None:
    print(f"[start] Free disk on {ROOT.drive}: {free_gb(ROOT):.2f} GB")

    # 1. MIT ADCD-Net weights (462 MB)
    adcd_dir = MODELS / "adcd_net"
    adcd_dir.mkdir(parents=True, exist_ok=True)
    if free_gb(ROOT) > 10:
        print("\n=== 1/4 tls8012/adcd_tuned (MIT, ~462 MB) ===")
        for fn in ["ADCDNet.pth", "docres.pkl", "heatmap_clf.json", "route_a/calibration.json", "LICENSE"]:
            dst = adcd_dir / fn
            if dst.exists() and dst.stat().st_size > 0:
                print(f"  [skip] {fn} ({dst.stat().st_size/1e6:.2f} MB)")
                continue
            p = hf_hub_download(
                repo_id="tls8012/adcd_tuned",
                filename=fn,
                repo_type="model",
                local_dir=str(adcd_dir),
            )
            print(f"  [ok] {fn} -> {Path(p).stat().st_size/1e6:.2f} MB")
        print(f"  Total adcd_net/: {dir_mb(adcd_dir):.1f} MB | Free: {free_gb(ROOT):.2f} GB")

    # 2. tls8012/receipt_forgery_dataset (~2.9 GB core + AI edits)
    korie_dir = BENCH / "korie_receipt_forgery"
    korie_dir.mkdir(parents=True, exist_ok=True)
    if free_gb(ROOT) > 15:
        print("\n=== 2/4 tls8012/receipt_forgery_dataset (KORIE, ~2.9 GB) ===")
        snapshot_download(
            repo_id="tls8012/receipt_forgery_dataset",
            repo_type="dataset",
            local_dir=str(korie_dir),
            allow_patterns=[
                "README.md",
                "manifest.csv",
                "tampered/**",
                "controls/**",
                "originals/korie/**",
                "ai/edit_low/**",
                "ai/edit_medium/**",
            ],
            max_workers=4,
        )
        # Drop .cache inside local_dir if any clutter
        print(f"  Total korie_receipt_forgery/: {dir_mb(korie_dir):.1f} MB | Free: {free_gb(ROOT):.2f} GB")

    # 3. Jason37437/Doc-Protocol-Data (1.57 GB zip -> extract & remove zip)
    dp_dir = BENCH / "doc_protocol_data"
    dp_dir.mkdir(parents=True, exist_ok=True)
    marker = dp_dir / "_extracted.ok"
    if not marker.exists() and free_gb(ROOT) > 12:
        print("\n=== 3/4 Jason37437/Doc-Protocol-Data (T-SROIE/OSTF/TPIC-13/RTM, 1.57 GB) ===")
        zpath = dp_dir / "cutted_datasets_fakes.zip"
        if not zpath.exists():
            hf_hub_download(
                repo_id="Jason37437/Doc-Protocol-Data",
                filename="README.md",
                repo_type="dataset",
                local_dir=str(dp_dir),
            )
            hf_hub_download(
                repo_id="Jason37437/Doc-Protocol-Data",
                filename="cutted_datasets_fakes.zip",
                repo_type="dataset",
                local_dir=str(dp_dir),
            )
        print(f"  Extracting {zpath.name} ({zpath.stat().st_size/1e6:.1f} MB)...")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(dp_dir)
        marker.write_text("ok", encoding="utf-8")
        # Remove zip to conserve disk (keep extracted files only)
        zpath.unlink(missing_ok=True)
        # Also remove HF .cache inside dp_dir if duplicated
        print(f"  Total doc_protocol_data/: {dir_mb(dp_dir):.1f} MB | Free: {free_gb(ROOT):.2f} GB")
    else:
        print(f"\n=== 3/4 Doc-Protocol-Data already extracted ({dir_mb(dp_dir):.1f} MB) ===")

    # 4. kriyam-ai/kriyam-tamperflow (annotations + C0 pristine, ~804 MB)
    kr_dir = BENCH / "kriyam_tamperflow"
    kr_dir.mkdir(parents=True, exist_ok=True)
    if free_gb(ROOT) > 12:
        print("\n=== 4/4 kriyam-ai/kriyam-tamperflow (Indian C0 + annotations, ~804 MB) ===")
        snapshot_download(
            repo_id="kriyam-ai/kriyam-tamperflow",
            repo_type="dataset",
            local_dir=str(kr_dir),
            allow_patterns=[
                "README.md",
                "metadata.jsonl",
                "annotations/**",
                "images/*_C0.png",
            ],
            max_workers=4,
        )
        print(f"  Total kriyam_tamperflow/: {dir_mb(kr_dir):.1f} MB | Free: {free_gb(ROOT):.2f} GB")

    print(f"\n[done] Free disk on {ROOT.drive}: {free_gb(ROOT):.2f} GB")


if __name__ == "__main__":
    main()
