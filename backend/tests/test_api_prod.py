"""Production API contract, security header, magic-byte & session-safety tests."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_metrics_and_security_headers() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("x-frame-options") == "DENY"
    assert r.headers.get("referrer-policy") == "no-referrer"
    assert "x-request-id" in r.headers
    body = r.json()
    assert body["status"] == "ok"
    assert body["version"] == "0.2.0"

    m = client.get("/metrics")
    assert m.status_code == 200
    mb = m.json()
    assert "active_sessions" in mb and "total_analyses" in mb


def test_rejects_bad_magic_bytes_with_415() -> None:
    fake = b"MZ\x90\x00not_a_real_pdf_or_image_payload"
    r = client.post("/analyze", files={"file": ("evil.pdf", fake, "application/pdf")})
    assert r.status_code == 415


def test_rejects_path_traversal_on_artifact_endpoint() -> None:
    r = client.get("/files/app_abcd1234/..%2F..%2Fpyproject.toml")
    assert r.status_code == 404
    r2 = client.get("/files/bad!id/page_1_v1.png")
    assert r2.status_code == 404


def test_sse_analyze_preset_a_streams_valid_response() -> None:
    with client.stream("POST", "/analyze?preset=A") as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]
        final = None
        for line in r.iter_lines():
            if line.startswith("data: "):
                evt = json.loads(line[6:])
                if evt.get("stage") == "complete":
                    final = evt["result"]
        assert final is not None
        assert final["verdict"] == "PASS"
        assert final["eval_metrics"]["reconciliation_rate"] == 1.0


def test_presets_and_stack_audit() -> None:
    p = client.get("/presets")
    assert p.status_code == 200
    assert {x["id"] for x in p.json()} == {"A", "B", "C", "D"}

    sa = client.get("/stack-audit")
    assert sa.status_code == 200
    comps = {c["name"]: c for c in sa.json()["components"]}
    assert comps["PyMuPDF / fitz"]["status"] == "excluded"
    assert comps["ADCD-Net (ICCV 2025, MIT)"]["status"] == "optional"
    assert "ForensicUNetR34 10ch (R14b/R14c)" in comps
    assert comps["ForensicUNetR34 10ch (R14b/R14c)"]["status"] == "optional"
    assert "Jason37437/RiSE-9 (DINOv3-L/16)" in comps


def test_adcd_opt_in_toggle(monkeypatch) -> None:
    from app.config import settings

    # Default off -> adcd_url must remain None on Preset A
    assert settings.enable_adcd is False
    # Opt-in on -> Preset C emits real ADCD-Net heatmap PNG cleanly
    monkeypatch.setattr(settings, "enable_adcd", True)
    with client.stream("POST", "/analyze?preset=C") as r:
        assert r.status_code == 200
        final = None
        for line in r.iter_lines():
            if line.startswith("data: "):
                evt = json.loads(line[6:])
                if evt.get("stage") == "complete":
                    final = evt["result"]
    assert final is not None
    assert final["verdict"].startswith("FLAGGED")
    adcd_url = final["pages"][0]["adcd_url"]
    assert adcd_url is not None and "adcd_1_" in adcd_url
    img_r = client.get(adcd_url)
    assert img_r.status_code == 200 and img_r.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert any("ADCD-Net" in p for p in final["active_plugins"])


def test_r14b_opt_in_toggle(monkeypatch) -> None:
    from app.config import settings

    assert settings.enable_r14b is False
    monkeypatch.setattr(settings, "enable_r14b", True)
    with client.stream("POST", "/analyze?preset=C") as r:
        assert r.status_code == 200
        final = None
        for line in r.iter_lines():
            if line.startswith("data: "):
                evt = json.loads(line[6:])
                if evt.get("stage") == "complete":
                    final = evt["result"]
    assert final is not None
    assert final["verdict"].startswith("FLAGGED")
    unet_url = final["pages"][0]["unet_url"]
    assert unet_url is not None and "unet_1_" in unet_url
    img_r = client.get(unet_url)
    assert img_r.status_code == 200 and img_r.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert any("UNetR34" in p for p in final["active_plugins"])


def test_bankstatemently_all_5_pass() -> None:
    from pathlib import Path
    from app.pipeline.extractor import _extract_digital_pdf
    from app.pipeline.l3_ledger_math import run_l3_ledger_math

    bsb_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "bankstatemently" / "data"
    if not (bsb_dir / "metadata.jsonl").is_file():
        return
    meta_rows = [
        json.loads(ln)
        for ln in (bsb_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    total_rows = 0
    for info in meta_rows:
        raw = (bsb_dir / info["file_name"]).read_bytes()
        rows, metas, _, _ = _extract_digital_pdf(raw)
        l3, recon, cont, _ = run_l3_ledger_math(rows, metas)
        assert len(rows) == info["transactionCount"], f"{info['id']}: {len(rows)} != {info['transactionCount']}"
        assert recon == 1.0, f"{info['id']}: recon={recon}"
        assert cont is True, f"{info['id']}: cont={cont}"
        assert l3.status == "pass", f"{info['id']}: {l3.anomalies}"
        total_rows += len(rows)
    assert total_rows == 99
