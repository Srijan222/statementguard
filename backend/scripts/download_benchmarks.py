"""Download & stage public Hugging Face datasets for StatementGuard PhD benchmark & training.

Datasets staged into ``backend/benchmarks/`` (gitignored):
  1. ``Bankstatemently/bank-statement-parsing-benchmark`` (MIT — full repo snapshot)
  2. ``AgamiAI/Indian-Bank-Statements`` (Apache-2.0 — PDF + JSON pairs, up to 25 files)
  3. ``vankey/RealText-V2`` (CC-BY-NC-4.0, eval/research only — streamed subset)
  4. ``Scam-AI/AIForge-Doc-v2`` (CC-BY-NC-SA-4.0, eval/research only — streamed paired authentic + forged)
  5. ``Jason37437/RealText-V2-Syn25k`` (optional synthetic fallback/expansion)

Gracefully reports gated/auth-required repos without crashing.
"""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
REPORT_PATH = BENCH_DIR / "download_status.json"


def download_bankstatemently() -> dict:
    out = BENCH_DIR / "bankstatemently"
    out.mkdir(parents=True, exist_ok=True)
    try:
        path = snapshot_download(
            repo_id="Bankstatemently/bank-statement-parsing-benchmark",
            repo_type="dataset",
            local_dir=str(out),
        )
        pdfs = list(out.rglob("*.pdf"))
        return {"dataset": "Bankstatemently/bank-statement-parsing-benchmark", "license": "MIT", "status": "ok", "pdf_count": len(pdfs), "path": path}
    except Exception as exc:
        return {"dataset": "Bankstatemently/bank-statement-parsing-benchmark", "license": "MIT", "status": "error", "error": str(exc)[:260]}


def download_agami_indian() -> dict:
    out = BENCH_DIR / "agami_indian"
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    try:
        files = api.list_repo_files("AgamiAI/Indian-Bank-Statements", repo_type="dataset")
        pdfs = sorted(f for f in files if f.lower().endswith(".pdf"))
        jsons = sorted(f for f in files if f.lower().endswith(".json"))
        # Download up to 15 PDFs + matching JSONs
        downloaded = []
        target_stems = {Path(p).stem for p in pdfs[:15]}
        targets = [f for f in files if (f.lower().endswith((".pdf", ".json")) and Path(f).stem in target_stems) or f.lower().endswith(".md")][:40]
        if not targets:
            # Handle parquet/other repo layouts
            targets = [f for f in files if f.lower().endswith((".parquet", ".jsonl", ".json", ".pdf"))][:10]
        for fname in targets:
            hf_hub_download(
                repo_id="AgamiAI/Indian-Bank-Statements",
                filename=fname,
                repo_type="dataset",
                local_dir=str(out),
            )
            downloaded.append(fname)
        return {
            "dataset": "AgamiAI/Indian-Bank-Statements",
            "license": "Apache-2.0",
            "status": "ok",
            "total_repo_files": len(files),
            "downloaded_count": len(downloaded),
            "sample_files": downloaded[:10],
        }
    except Exception as exc:
        return {"dataset": "AgamiAI/Indian-Bank-Statements", "license": "Apache-2.0", "status": "error", "error": str(exc)[:260]}


def probe_and_stream_forgery(repo_id: str, license_str: str, subdir: str, max_items: int = 160) -> dict:
    out = BENCH_DIR / subdir
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    try:
        info = api.dataset_info(repo_id)
        files = [s.rfilename for s in (info.siblings or [])]
    except Exception as exc:
        return {"dataset": repo_id, "license": license_str, "status": "error", "error": str(exc)[:260]}

    # Attempt HF datasets streaming mode
    try:
        from datasets import load_dataset
        from PIL import Image

        ds = load_dataset(repo_id, streaming=True)
        split_name = "test" if "test" in ds else ("train" if "train" in ds else next(iter(ds.keys())))
        stream = ds[split_name]
        meta_rows = []
        img_dir = out / "images"
        mask_dir = out / "masks"
        img_dir.mkdir(exist_ok=True)
        mask_dir.mkdir(exist_ok=True)

        keys_seen = None
        for idx, row in enumerate(stream):
            if idx >= max_items:
                break
            if keys_seen is None:
                keys_seen = list(row.keys())

            rec = {"idx": idx}
            for k, v in row.items():
                if isinstance(v, Image.Image):
                    if "mask" in k.lower():
                        mp = mask_dir / f"{idx:04d}_{k}.png"
                        v.save(mp)
                        rec[k] = str(mp.relative_to(BENCH_DIR))
                    else:
                        ip = img_dir / f"{idx:04d}_{k}.jpg"
                        v.convert("RGB").save(ip, format="JPEG", quality=95)
                        rec[k] = str(ip.relative_to(BENCH_DIR))
                elif isinstance(v, (str, int, float, bool)) or v is None:
                    rec[k] = v
                elif isinstance(v, (list, dict)):
                    rec[k] = v
            meta_rows.append(rec)

        (out / "metadata.jsonl").write_text(
            "\n".join(json.dumps(r, default=str) for r in meta_rows), encoding="utf-8"
        )
        return {
            "dataset": repo_id,
            "license": license_str,
            "status": "ok",
            "split": split_name,
            "saved_items": len(meta_rows),
            "columns": keys_seen,
            "repo_file_count": len(files),
        }
    except Exception as exc:
        return {
            "dataset": repo_id,
            "license": license_str,
            "status": "stream_error",
            "repo_file_count": len(files),
            "sample_files": files[:10],
            "error": str(exc)[:300],
        }


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    report = []

    print("1/5 Downloading Bankstatemently/bank-statement-parsing-benchmark...", flush=True)
    r1 = download_bankstatemently()
    print("   ->", r1.get("status"), r1.get("pdf_count", r1.get("error")), flush=True)
    report.append(r1)

    print("2/5 Downloading AgamiAI/Indian-Bank-Statements...", flush=True)
    r2 = download_agami_indian()
    print("   ->", r2.get("status"), r2.get("downloaded_count", r2.get("error")), flush=True)
    report.append(r2)

    print("3/5 Streaming vankey/RealText-V2 (up to 160 items)...", flush=True)
    r3 = probe_and_stream_forgery("vankey/RealText-V2", "CC-BY-NC-4.0 (eval/research)", "realtext_v2", max_items=160)
    print("   ->", r3.get("status"), r3.get("saved_items", r3.get("error")), flush=True)
    report.append(r3)

    print("4/5 Streaming Scam-AI/AIForge-Doc-v2 (up to 120 items)...", flush=True)
    r4 = probe_and_stream_forgery("Scam-AI/AIForge-Doc-v2", "CC-BY-NC-SA-4.0 (eval/research)", "aiforge_doc_v2", max_items=120)
    print("   ->", r4.get("status"), r4.get("saved_items", r4.get("error")), flush=True)
    report.append(r4)

    print("5/5 Checking Scam-AI/AIForge-Doc-v1 & Jason37437/RealText-V2-Syn25k...", flush=True)
    r5 = probe_and_stream_forgery("Scam-AI/AIForge-Doc-v1", "CC-BY-NC-SA-4.0 (eval/research)", "aiforge_doc_v1", max_items=80)
    print("   -> AIForge-v1:", r5.get("status"), r5.get("saved_items", r5.get("error")), flush=True)
    report.append(r5)

    r6 = probe_and_stream_forgery("Jason37437/RealText-V2-Syn25k", "Check card (eval/research)", "realtext_syn25k", max_items=120)
    print("   -> RealText-Syn25k:", r6.get("status"), r6.get("saved_items", r6.get("error")), flush=True)
    report.append(r6)

    # Note Kaggle Find-It-Again! honestly
    report.append({
        "dataset": "nikita2998/find-it-again-dataset (Kaggle / ICDAR 2023)",
        "license": "Research / Kaggle Terms",
        "status": "requires_kaggle_auth" if not (Path.home() / ".kaggle" / "kaggle.json").is_file() else "kaggle_creds_found",
        "note": "Place extracted files under backend/benchmarks/find_it_again/ or configure ~/.kaggle/kaggle.json.",
    })

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DONE! Saved status ->", REPORT_PATH, flush=True)


if __name__ == "__main__":
    main()
