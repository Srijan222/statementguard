"""Download balanced, language-deconfounded RealText-V2 scale set (1,200 MORE disjoint docs)
+ Find-It-Again! official train & val splits (strictly disjoint from test & practice/).

Eliminates the language-class confound discovered in Round 0 VAL audit (where en was 1.61:1 forged:auth
while ar/zh/id/ms had more authentic docs!). Strictly excludes heldout_test_split.json and
dualnet_v4_val_split.json so ALL 5 rounds share the EXACT same frozen VAL (87) & TEST (46) splits!
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

BACKEND_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = BACKEND_DIR / "benchmarks"
META_PATH = BENCH_DIR / "realtext_v2_meta" / "metadata.parquet"
HELDOUT_PATH = BENCH_DIR / "realtext_v2_balanced" / "heldout_test_split.json"
VAL_PATH = BACKEND_DIR / "models" / "dualnet_v4_val_split.json"
RT_500_MANIFEST = BENCH_DIR / "realtext_v2_train500" / "manifest.jsonl"
RT_BAL_MANIFEST = BENCH_DIR / "realtext_v2_balanced" / "manifest.jsonl"
OUT_RT = BENCH_DIR / "realtext_v2_scale1200"
OUT_FIA = BENCH_DIR / "find_it_again"


def fetch_realtext_balanced_1200() -> int:
    OUT_RT.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_RT / "images"
    mask_dir = OUT_RT / "masks"
    img_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)

    exclude = set()
    for p in (HELDOUT_PATH, VAL_PATH):
        if p.is_file():
            exclude.update(r["sample_id"] for r in json.loads(p.read_text(encoding="utf-8")))
    for mp in (RT_500_MANIFEST, RT_BAL_MANIFEST):
        if mp.is_file():
            exclude.update(json.loads(l)["sample_id"] for l in mp.read_text(encoding="utf-8").splitlines() if l.strip())

    df = pd.read_parquet(META_PATH)
    df = df[~df["sample_id"].isin(exclude)]
    b_df = df[(df["type"] == "black") & (df["has_mask"] == True)]
    w_df = df[df["type"] == "white"]

    # EXACT 1:1 forged:authentic balance INSIDE every single language (kills language shortcut!)
    quotas = {"en": 300, "ms": 80, "id": 80, "th": 40, "zh": 60, "ar": 40}  # 600 + 600 = 1,200 docs
    parts = []
    for lang, q in quotas.items():
        bl = b_df[b_df["language_code"] == lang]
        wl = w_df[w_df["language_code"] == lang]
        n = min(q, len(bl), len(wl))
        if n > 0:
            parts.append(bl.sample(n=n, random_state=2026))
            parts.append(wl.sample(n=n, random_state=2026))
    selected = pd.concat(parts).reset_index(drop=True)
    print(f"Fetching {len(selected)} strictly balanced disjoint RealText-V2 docs (1:1 per lang)...", flush=True)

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
    print(f"RealText-V2 scale1200 DONE: {len(recs)} docs (forged={sum(r['is_forged'] for r in recs)})", flush=True)
    return len(recs)


def fetch_findit_train_val() -> int:
    repo = "Tarakeshwaran/CIT_Hackathon_PS13_doctamper"
    api = HfApi()
    files = api.list_repo_files(repo, repo_type="dataset")
    want = [
        f
        for f in files
        if f in ("train_findit/findit2/train.txt", "train_findit/findit2/val.txt")
        or f.startswith("train_findit/findit2/train/")
        or f.startswith("train_findit/findit2/val/")
    ]
    print(f"Fetching {len(want)} Find-It-Again train+val files (zero overlap with test/practice)...", flush=True)

    def _dl(f: str) -> bool:
        dst = OUT_FIA / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file():
            dst.write_bytes(Path(hf_hub_download(repo, f, repo_type="dataset")).read_bytes())
        return True

    ok = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        for f in as_completed([pool.submit(_dl, x) for x in want]):
            try:
                if f.result():
                    ok += 1
            except Exception:
                pass
    print(f"Find-It-Again train+val DONE: {ok}/{len(want)}", flush=True)
    return ok


if __name__ == "__main__":
    fetch_findit_train_val()
    fetch_realtext_balanced_1200()
