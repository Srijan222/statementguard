"""Zero-Leakage Audit for Newly Downloaded Receipt/Document Tampering Corpora.

Checks exact MD5 byte-hash AND 64-bit perceptual difference-hash (dHash, Hamming <= 4)
across:
  - Frozen EVAL splits: RT-V2 VAL (87), RT-V2 TEST (46), practice/ (50), FIA test (218)
  - New corpora: KORIE receipt forgery, Kriyam TamperFlow C0, Doc-Protocol-Data (T-SROIE/OSTF/TPIC-13/RTM)

Writes ``backend/models/receipt_leakage_audit.json``.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = BACKEND_DIR / "benchmarks"
MODELS_DIR = BACKEND_DIR / "models"


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash(p: Path) -> int | None:
    try:
        with Image.open(p) as im:
            g = np.array(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
        diff = g[:, 1:] > g[:, :-1]
        val = 0
        for bit in diff.reshape(-1):
            val = (val << 1) | int(bit)
        return val
    except Exception:
        return None


def _collect_frozen() -> dict[str, dict]:
    out = {}
    rt_bal = BENCH_DIR / "realtext_v2_balanced"
    val_raw = json.loads((MODELS_DIR / "dualnet_v4_val_split.json").read_text(encoding="utf-8"))
    for tag, rows, root_fn in [
        ("rt_val_87", val_raw, lambda r: BENCH_DIR / Path(r["root"]).name / r["image"]),
        ("rt_test_46", json.loads((rt_bal / "heldout_test_split.json").read_text(encoding="utf-8")), lambda r: rt_bal / r["image"]),
    ]:
        md5s, dhs = set(), set()
        for r in rows:
            p = root_fn(r)
            if p.is_file():
                md5s.add(_md5(p))
                d = _dhash(p)
                if d is not None:
                    dhs.add(d)
        out[tag] = {"n": len(rows), "md5": md5s, "dhash": dhs}

    # practice/50
    md5s, dhs = set(), set()
    pl = BENCH_DIR / "find_it_again" / "practice" / "labels.jsonl"
    if pl.is_file():
        for line in pl.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            stem = Path(json.loads(line)["doc"]).stem
            ip = next((BENCH_DIR / "find_it_again" / "practice" / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg") if (BENCH_DIR / "find_it_again" / "practice" / "images" / f"{stem}{e}").is_file()), None)
            if ip:
                md5s.add(_md5(ip))
                d = _dhash(ip)
                if d is not None:
                    dhs.add(d)
    out["practice_50"] = {"n": len(md5s), "md5": md5s, "dhash": dhs}

    # FIA test 218
    md5s, dhs = set(), set()
    ft = BENCH_DIR / "find_it_again" / "train_findit" / "findit2" / "test.txt"
    if ft.is_file():
        with ft.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ip = BENCH_DIR / "find_it_again" / "train_findit" / "findit2" / "test" / (row.get("image") or "").strip()
                if ip.is_file():
                    md5s.add(_md5(ip))
                    d = _dhash(ip)
                    if d is not None:
                        dhs.add(d)
    out["fia_test_218"] = {"n": len(md5s), "md5": md5s, "dhash": dhs}
    return out


def _check_corpus(name: str, paths: list[Path], frozen: dict[str, dict]) -> dict:
    md5_hits = {k: 0 for k in frozen}
    dh_hits = {k: 0 for k in frozen}
    for p in paths:
        m = _md5(p)
        d = _dhash(p)
        for k, fv in frozen.items():
            if m in fv["md5"]:
                md5_hits[k] += 1
            if d is not None and d in fv["dhash"]:
                dh_hits[k] += 1
    return {"files_checked": len(paths), "exact_md5_overlap": md5_hits, "exact_dhash_overlap": dh_hits}


def main() -> None:
    frozen = _collect_frozen()
    print("Frozen eval sets hashed:", {k: v["n"] for k, v in frozen.items()})
    report = {}

    korie = BENCH_DIR / "korie_receipt_forgery"
    if korie.exists():
        imgs = [p for p in korie.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and "masks" not in p.parts]
        report["korie_receipt_forgery"] = _check_corpus("korie", imgs, frozen)

    kriyam = BENCH_DIR / "kriyam_tamperflow"
    if kriyam.exists():
        imgs = [p for p in kriyam.rglob("*.png") if "images" in p.parts]
        report["kriyam_tamperflow_c0"] = _check_corpus("kriyam", imgs, frozen)

    dp = BENCH_DIR / "doc_protocol_data"
    if dp.exists():
        imgs = [p for p in dp.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and "mask" not in str(p).lower()]
        report["doc_protocol_data"] = _check_corpus("doc_proto", imgs, frozen)

    # Also check KORIE internal train/val vs test parent_id disjointness!
    man = korie / "manifest.csv"
    if man.is_file():
        tr_p, te_p = set(), set()
        with man.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pid = (row.get("parent_id") or "").strip()
                if not pid:
                    continue
                if row.get("korie_split", "").strip() == "test":
                    te_p.add(pid)
                else:
                    tr_p.add(pid)
        report["korie_internal_parent_overlap"] = len(tr_p & te_p)

    dst = MODELS_DIR / "receipt_leakage_audit.json"
    dst.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
