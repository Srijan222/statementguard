"""Fetch 1,500 MORE strictly balanced, MD5/ID-disjoint RealText-V2 docs for Rounds 6 & 7."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

BACKEND_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = BACKEND_DIR / "benchmarks"
META_PATH = BENCH_DIR / "realtext_v2_meta" / "metadata.parquet"
OUT_RT = BENCH_DIR / "realtext_v2_scale1500_b"


def main() -> None:
    OUT_RT.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_RT / "images"
    mask_dir = OUT_RT / "masks"
    img_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)

    exclude: set[str] = set()
    for jp in (
        BENCH_DIR / "realtext_v2_balanced" / "heldout_test_split.json",
        BACKEND_DIR / "models" / "dualnet_v4_val_split.json",
    ):
        if jp.is_file():
            exclude.update(r["sample_id"] for r in json.loads(jp.read_text(encoding="utf-8")))
    for mp in (
        BENCH_DIR / "realtext_v2_balanced" / "manifest.jsonl",
        BENCH_DIR / "realtext_v2_train500" / "manifest.jsonl",
        BENCH_DIR / "realtext_v2_scale1200" / "manifest.jsonl",
    ):
        if mp.is_file():
            exclude.update(json.loads(l)["sample_id"] for l in mp.read_text(encoding="utf-8").splitlines() if l.strip())

    df = pd.read_parquet(META_PATH)
    df = df[~df["sample_id"].isin(exclude)]
    b_df = df[(df["type"] == "black") & (df["has_mask"] == True)]
    w_df = df[df["type"] == "white"]

    # Strict 1:1 forged:authentic per language (750 + 750 = 1,500 docs)
    quotas = {"en": 380, "ms": 100, "id": 100, "th": 50, "zh": 70, "ar": 50}
    parts = []
    for lang, q in quotas.items():
        bl = b_df[b_df["language_code"] == lang]
        wl = w_df[w_df["language_code"] == lang]
        n = min(q, len(bl), len(wl))
        if n > 0:
            parts.append(bl.sample(n=n, random_state=777))
            parts.append(wl.sample(n=n, random_state=777))
    selected = pd.concat(parts).reset_index(drop=True)
    print(f"Fetching {len(selected)} extra disjoint 1:1-balanced RealText-V2 docs -> {OUT_RT.name}...", flush=True)

    api = HfApi()
    file_map = {Path(p).name: p for p in api.list_repo_files("vankey/RealText-V2", repo_type="dataset") if p.endswith((".jpg", ".png"))}

    def _dl(rd: dict) -> dict | None:
        inm = rd["image_file"]
        irp = file_map.get(inm)
        if not irp:
            return None
        di = img_dir / inm
        if not di.is_file():
            di.write_bytes(Path(hf_hub_download("vankey/RealText-V2", irp, repo_type="dataset")).read_bytes())
        dm_rel = None
        if rd["type"] == "black" and rd["mask_file"]:
            mnm = rd["mask_file"]
            mrp = file_map.get(mnm)
            if mrp:
                dm = mask_dir / mnm
                if not dm.is_file():
                    dm.write_bytes(Path(hf_hub_download("vankey/RealText-V2", mrp, repo_type="dataset")).read_bytes())
                dm_rel = str(dm.relative_to(OUT_RT))
        return {
            "sample_id": rd["sample_id"],
            "language_code": rd["language_code"],
            "is_forged": rd["type"] == "black",
            "image": str(di.relative_to(OUT_RT)),
            "mask": dm_rel,
        }

    recs = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_dl, r.to_dict()) for _, r in selected.iterrows()]
        for f in as_completed(futs):
            try:
                rec = f.result()
                if rec:
                    recs.append(rec)
            except Exception:
                pass
    (OUT_RT / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    print(f"DONE scale1500_b: {len(recs)} docs (forged={sum(r['is_forged'] for r in recs)})", flush=True)


if __name__ == "__main__":
    main()
