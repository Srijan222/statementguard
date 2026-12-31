"""Download 500 additional RealText-V2 docs strictly DISJOINT from heldout_test_split.json for ForensicDualNet v4."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "vankey/RealText-V2"
BASE_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
META_PATH = BASE_DIR / "realtext_v2_meta" / "metadata.parquet"
HELDOUT_PATH = BASE_DIR / "realtext_v2_balanced" / "heldout_test_split.json"
OUT_DIR = BASE_DIR / "realtext_v2_train500"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_DIR / "images"
    mask_dir = OUT_DIR / "masks"
    img_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)

    heldout_ids = set()
    if HELDOUT_PATH.is_file():
        heldout_ids = {r["sample_id"] for r in json.loads(HELDOUT_PATH.read_text(encoding="utf-8"))}

    df = pd.read_parquet(META_PATH)
    df = df[~df["sample_id"].isin(heldout_ids)]

    # Use diverse English + SEA + Chinese/Arabic docs for maximum real-world forgery generalization!
    b_df = df[(df["type"] == "black") & (df["has_mask"] == True)]
    w_df = df[df["type"] == "white"]
    sel_b = pd.concat([
        b_df[b_df["language_code"] == "en"].sample(n=140, random_state=7),
        b_df[b_df["language_code"].isin(["ms", "id", "th"])].sample(n=70, random_state=7),
        b_df[b_df["language_code"].isin(["zh", "ar"])].sample(n=40, random_state=7),
    ])
    sel_w = pd.concat([
        w_df[w_df["language_code"] == "en"].sample(n=140, random_state=7),
        w_df[w_df["language_code"].isin(["ms", "id", "th"])].sample(n=70, random_state=7),
        w_df[w_df["language_code"].isin(["zh", "ar"])].sample(n=40, random_state=7),
    ])
    selected = pd.concat([sel_b, sel_w]).reset_index(drop=True)

    api = HfApi()
    file_map = {Path(p).name: p for p in api.list_repo_files(REPO, repo_type="dataset") if p.endswith((".jpg", ".png"))}

    def _fetch(rd: dict) -> dict | None:
        inm = rd["image_file"]
        irp = file_map.get(inm)
        if not irp:
            return None
        di = img_dir / inm
        if not di.is_file():
            li = hf_hub_download(REPO, irp, repo_type="dataset")
            di.write_bytes(Path(li).read_bytes())
        dm_rel = None
        if rd["type"] == "black" and rd["mask_file"]:
            mnm = rd["mask_file"]
            mrp = file_map.get(mnm)
            if mrp:
                dm = mask_dir / mnm
                if not dm.is_file():
                    lm = hf_hub_download(REPO, mrp, repo_type="dataset")
                    dm.write_bytes(Path(lm).read_bytes())
                dm_rel = str(dm.relative_to(OUT_DIR))
        return {
            "sample_id": rd["sample_id"],
            "language_code": rd["language_code"],
            "is_forged": rd["type"] == "black",
            "image": str(di.relative_to(OUT_DIR)),
            "mask": dm_rel,
        }

    recs = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_fetch, r.to_dict()) for _, r in selected.iterrows()]
        for f in as_completed(futs):
            try:
                rec = f.result()
                if rec:
                    recs.append(rec)
            except Exception:
                pass

    (OUT_DIR / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    print(f"DONE! Staged {len(recs)} disjoint RealText-V2 train docs (forged={sum(r['is_forged'] for r in recs)}) -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
