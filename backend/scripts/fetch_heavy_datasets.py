"""Download heavy previously-skipped ungated corpora safely within free disk budget.

1. ``vankey/RealText-V1`` (CC-BY-NC-4.0, ungated, ~640 MB) — 1K labeled + 1.2K eval Chinese forged docs.
2. ``MohamedDhouib1/TDoc-2.8M`` (MIT, CVPR Findings 2026, ungated) — smallest shard ``shard_000764.tar.zst``
   (~6.96 GB): extracts up to ``--tdoc-limit`` (default 1,200) forged image+mask pairs with ``zstandard`` + ``tarfile``,
   then DELETES the raw 6.96 GB archive immediately to keep disk footprint tiny (~150-350 MB)!

NOTE: ``Jason37437/RealText-V2-Syn25k`` (27.2 GB single syn.tgz) still leaves <13 GB headroom on C:
so we check free GB explicitly before touching anything heavy.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import tarfile
from pathlib import Path

import zstandard as zstd
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / (1024**3)


def dir_mb(p: Path) -> float:
    if not p.exists():
        return 0.0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024**2)


def fetch_realtext_v1() -> None:
    dst = BENCH / "realtext_v1"
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "_done.ok").exists():
        print(f"[skip] realtext_v1 already present ({dir_mb(dst):.1f} MB)")
        return
    print(f"\n=== 1/2 vankey/RealText-V1 (CC-BY-NC-4.0, ~640 MB) | Free: {free_gb():.2f} GB ===")
    snapshot_download(
        repo_id="vankey/RealText-V1",
        repo_type="dataset",
        local_dir=str(dst),
        allow_patterns=["README.md", "metadata.parquet", "metadata.csv", "train/**", "stage1_test/**"],
        max_workers=6,
    )
    (dst / "_done.ok").write_text("ok", encoding="utf-8")
    print(f"[ok] realtext_v1/: {dir_mb(dst):.1f} MB | Free: {free_gb():.2f} GB")


def fetch_tdoc_sample(limit: int = 1200) -> None:
    dst = BENCH / "tdoc_sample"
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "_done.ok").exists():
        print(f"[skip] tdoc_sample already present ({dir_mb(dst):.1f} MB)")
        return
    if free_gb() < 18.0:
        print(f"[skip] Not enough free disk ({free_gb():.2f} GB < 18 GB) for TDoc 6.96 GB shard")
        return
    shard_name = "shards/shard_000764.tar.zst"
    tmp_dir = BENCH / "_tmp_tdoc"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== 2/2 MohamedDhouib1/TDoc-2.8M (MIT, {shard_name} ~6.96 GB) | Free: {free_gb():.2f} GB ===")
    zst_path = Path(
        hf_hub_download(
            repo_id="MohamedDhouib1/TDoc-2.8M",
            filename=shard_name,
            repo_type="dataset",
            local_dir=str(tmp_dir),
        )
    )
    print(f"Downloaded {zst_path.name} ({zst_path.stat().st_size/1e9:.2f} GB). Inspecting & extracting up to {limit} pairs...")

    img_dir = dst / "images"
    msk_dir = dst / "masks"
    meta_dir = dst / "meta"
    img_dir.mkdir(exist_ok=True)
    msk_dir.mkdir(exist_ok=True)
    meta_dir.mkdir(exist_ok=True)

    # First pass streaming through tar.zst without decompressing full 7+ GB to disk!
    sample_names: list[str] = []
    saved = 0
    saved_stems: set[str] = set()
    by_stem: dict[str, list[tuple[str, bytes]]] = {}

    dctx = zstd.ZstdDecompressor()
    with zst_path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        with tarfile.open(fileobj=reader, mode="r|*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                if len(sample_names) < 25:
                    sample_names.append(f"{member.name} ({member.size} B)")
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                data = fobj.read()
                p = Path(member.name)
                # Store files grouped cleanly preserving relative structure up to limit files
                out_p = dst / "raw" / p.name
                out_p.parent.mkdir(parents=True, exist_ok=True)
                # Handle generic img/mask naming cleanly: group by directory+stem or prefix
                stem_key = p.stem.replace("_mask", "").replace("_gt", "").replace("_label", "")
                if len(saved_stems) < limit or stem_key in saved_stems:
                    sub_dir = dst / "extracted" / p.parent
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    (sub_dir / p.name).write_bytes(data)
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                        if stem_key not in saved_stems:
                            saved_stems.add(stem_key)
                        saved += 1
                    elif p.suffix.lower() == ".json":
                        (meta_dir / p.name).write_bytes(data)
                if len(saved_stems) >= limit and saved >= limit * 2:
                    break

    print("Sample tar members:", sample_names[:12])
    print(f"Extracted {saved} image/mask files ({len(saved_stems)} unique stems) -> {dir_mb(dst):.1f} MB")
    # Delete 6.96 GB raw shard immediately + HF tmp cache inside _tmp_tdoc
    shutil.rmtree(tmp_dir, ignore_errors=True)
    # Also remove any HF blob cache created for this huge shard if present
    (dst / "_sample_members.json").write_text(json.dumps(sample_names, indent=2), encoding="utf-8")
    (dst / "_done.ok").write_text(f"saved={saved},stems={len(saved_stems)}", encoding="utf-8")
    print(f"[ok] tdoc_sample/: {dir_mb(dst):.1f} MB | Raw 6.96 GB shard deleted | Free: {free_gb():.2f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtv1", action="store_true")
    ap.add_argument("--tdoc", action="store_true")
    ap.add_argument("--tdoc-limit", type=int, default=1200)
    args = ap.parse_args()
    if args.rtv1 or (not args.rtv1 and not args.tdoc):
        fetch_realtext_v1()
    if args.tdoc:
        fetch_tdoc_sample(limit=args.tdoc_limit)
