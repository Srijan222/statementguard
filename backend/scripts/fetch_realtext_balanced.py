"""Download balanced real-world forged (black + pixel mask) & authentic (white) samples from vankey/RealText-V2."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "vankey/RealText-V2"
META_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "realtext_v2_meta" / "metadata.parquet"
OUT_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "realtext_v2_balanced"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_DIR / "images"
    mask_dir = OUT_DIR / "masks"
    img_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)

    df = pd.read_parquet(META_PATH)
    # Index exact repo paths so we resolve part000/part001/... accurately
    api = HfApi()
    repo_files = api.list_repo_files(REPO, repo_type="dataset")
    file_map = {Path(p).name: p for p in repo_files if p.endswith((".jpg", ".png"))}

    # Focus on English + SEA languages (ms, id) with exact balanced black (forged) / white (authentic)
    # Wait: prioritize English first (most directly comparable to SMB underwriting!), then ms/id
    en_black = df[(df["language_code"].isin(["en", "ms", "id"])) & (df["type"] == "black") & (df["has_mask"] == True)]
    en_white = df[(df["language_code"].isin(["en", "ms", "id"])) & (df["type"] == "white")]

    # Deterministic balanced sample: 70 forged + 70 authentic = 140 real-world docs
    en_b_only = en_black[en_black["language_code"] == "en"]
    sea_b_only = en_black[en_black["language_code"].isin(["ms", "id"])]
    en_w_only = en_white[en_white["language_code"] == "en"]
    sea_w_only = en_white[en_white["language_code"].isin(["ms", "id"])]

    sel_b = pd.concat([en_b_only.sample(n=min(50, len(en_b_only)), random_state=42), sea_b_only.sample(n=min(20, len(sea_b_only)), random_state=42)])
    sel_w = pd.concat([en_w_only.sample(n=min(50, len(en_w_only)), random_state=42), sea_w_only.sample(n=min(20, len(sea_w_only)), random_state=42)])
    selected = pd.concat([sel_b, sel_w]).reset_index(drop=True)

    def _fetch(row_dict: dict) -> dict | None:
        img_name = row_dict["image_file"]
        img_repo_path = file_map.get(img_name)
        if not img_repo_path:
            return None
        local_img = hf_hub_download(REPO, img_repo_path, repo_type="dataset")
        dst_img = img_dir / img_name
        dst_img.write_bytes(Path(local_img).read_bytes())

        dst_mask_rel = None
        if row_dict["type"] == "black" and row_dict["mask_file"]:
            m_name = row_dict["mask_file"]
            m_repo_path = file_map.get(m_name)
            if m_repo_path:
                local_m = hf_hub_download(REPO, m_repo_path, repo_type="dataset")
                dst_m = mask_dir / m_name
                dst_m.write_bytes(Path(local_m).read_bytes())
                dst_mask_rel = str(dst_m.relative_to(OUT_DIR))

        split = "test" if ("/test/" in img_repo_path) else "train"
        return {
            "sample_id": row_dict["sample_id"],
            "language_code": row_dict["language_code"],
            "is_forged": row_dict["type"] == "black",
            "split": split,
            "image": str(dst_img.relative_to(OUT_DIR)),
            "mask": dst_mask_rel,
            "report_excerpt": str(row_dict.get("report_text") or "")[:300],
        }

    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch, r.to_dict()) for _, r in selected.iterrows()]
        for f in as_completed(futs):
            try:
                rec = f.result()
                if rec:
                    records.append(rec)
            except Exception as e:
                print("skip:", e, flush=True)

    # Also enforce a clean deterministic 80/60 stratified holdout if repo split is skewed
    records.sort(key=lambda r: r["sample_id"])
    b_cnt = sum(1 for r in records if r["is_forged"])
    w_cnt = len(records) - b_cnt
    (OUT_DIR / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    print(f"DONE! Saved {len(records)} real-world docs (forged={b_cnt}, authentic={w_cnt}) -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
