"""End-to-end pytest suite verifying Presets A, B, C, D, live stip merge, and licensing compliance."""

from __future__ import annotations

import importlib.util
from decimal import Decimal
from pathlib import Path

from app.config import settings
from app.pipeline.chase_agent import merge_stip_pdf_pages
from app.pipeline.orchestrator import run_analysis
from app.store import ApplicationRecord, store

SAMPLES_DIR = settings.samples_dir
PYPROJECT_PATH = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _make_record(app_id: str, filename: str, file_type: str, preset_id: str) -> ApplicationRecord:
    path = SAMPLES_DIR / filename
    assert path.is_file(), f"Missing preset file: {path}"
    store.reset_artifacts(app_id)
    return ApplicationRecord(
        application_id=app_id,
        document_name=filename,
        file_bytes=path.read_bytes(),
        file_type=file_type,
        monthly_debt_service=Decimal("4500.00"),
        preset_id=preset_id,
    )


def _assert_bboxes_normalized(resp) -> None:
    for tx in resp.transactions:
        for bb in (tx.bbox, tx.debit_bbox, tx.credit_bbox, tx.balance_bbox):
            if bb is None:
                continue
            assert 1 <= bb.page <= len(resp.pages)
            assert 0.0 <= bb.x0 <= bb.x1 <= 1.0
            assert 0.0 <= bb.y0 <= bb.y1 <= 1.0
    for ly in resp.layers:
        for a in ly.anomalies:
            if a.bbox is not None:
                assert 1 <= a.bbox.page <= len(resp.pages)
                assert 0.0 <= a.bbox.x0 <= a.bbox.x1 <= 1.0
                assert 0.0 <= a.bbox.y0 <= a.bbox.y1 <= 1.0


def test_no_agpl_pymupdf_dependency() -> None:
    content = PYPROJECT_PATH.read_text(encoding="utf-8").lower()
    assert "pymupdf" not in content
    assert "fitz" not in content
    assert importlib.util.find_spec("fitz") is None
    assert importlib.util.find_spec("pymupdf") is None


def test_preset_a_clean_baseline() -> None:
    rec = _make_record("test_preset_a", "preset_a_clean.pdf", "pdf", "A")
    resp = run_analysis(rec)

    assert resp.verdict == "PASS"
    assert resp.risk_score < 15
    assert len(resp.pages) == 3
    assert len(resp.transactions) == 45
    assert resp.eval_metrics.reconciliation_rate == 1.0
    assert resp.eval_metrics.continuity_ok is True
    assert resp.chase_state.status == "COMPLETE"
    for ly in resp.layers:
        assert ly.status == "pass", f"Unexpected non-pass layer on Preset A: {ly}"
    _assert_bboxes_normalized(resp)


def test_preset_b_vector_edit_flags_l1_and_l3() -> None:
    rec = _make_record("test_preset_b", "preset_b_vector_edit.pdf", "pdf", "B")
    resp = run_analysis(rec)

    assert resp.verdict == "FLAGGED: TAMPERING"
    assert resp.risk_score >= 85
    by_layer = {ly.layer: ly for ly in resp.layers}
    assert by_layer["L1_PDF"].status == "flag"
    l1_titles = " ".join(a.title.lower() for a in by_layer["L1_PDF"].anomalies)
    assert "eof" in l1_titles or "incremental" in l1_titles
    assert "editor" in l1_titles
    assert "font" in l1_titles or "baseline" in l1_titles

    assert by_layer["L3_MATH"].status == "flag"
    l3_row_breaks = [a for a in by_layer["L3_MATH"].anomalies if a.id.startswith("l3-rowbreak-")]
    assert len(l3_row_breaks) >= 1
    assert l3_row_breaks[0].bbox is not None
    assert l3_row_breaks[0].bbox.page == 2
    assert "100,000.00" in l3_row_breaks[0].detail
    _assert_bboxes_normalized(resp)


def test_preset_c_photo_splice_flags_l2_ela_math_passes() -> None:
    rec = _make_record("test_preset_c", "preset_c_photo_splice.jpg", "image", "C")
    resp = run_analysis(rec)

    by_layer = {ly.layer: ly for ly in resp.layers}
    assert by_layer["L1_PDF"].status == "na"
    assert by_layer["L2_VISUAL"].status == "flag", f"L2 failed to flag Preset C: {by_layer['L2_VISUAL']}"
    assert len(by_layer["L2_VISUAL"].anomalies) >= 1
    assert resp.pages[0].ela_url is not None
    assert by_layer["L3_MATH"].status == "pass", f"L3 should pass on math-consistent Preset C: {by_layer['L3_MATH']}"
    assert resp.verdict == "FLAGGED: VISUAL SPLICE"
    assert resp.risk_score >= 75
    _assert_bboxes_normalized(resp)


def test_preset_d_incomplete_then_stip_upload_completes() -> None:
    rec = _make_record("test_preset_d", "preset_d_missing_page.pdf", "pdf", "D")
    resp1 = run_analysis(rec, version_tag="v1")

    assert resp1.verdict == "INCOMPLETE"
    assert resp1.chase_state.status == "AWAITING_STIP"
    assert resp1.eval_metrics.continuity_ok is False
    assert len(resp1.chase_state.missing_slots) >= 1
    assert set(resp1.chase_state.messages.keys()) == {"en", "taglish", "es"}
    assert "Oct 10" in resp1.chase_state.messages["en"] or "Page 2" in resp1.chase_state.messages["en"]

    # Simulate borrower uploading Page 2
    page2_bytes = (SAMPLES_DIR / "preset_d_missing_page2.pdf").read_bytes()
    rec.file_bytes = merge_stip_pdf_pages(rec.file_bytes, page2_bytes)
    rec.stip_uploads += 1
    resp2 = run_analysis(rec, version_tag="v2")

    assert len(resp2.pages) == 3
    assert len(resp2.transactions) == 45
    assert resp2.verdict == "PASS"
    assert resp2.risk_score < 15
    assert resp2.eval_metrics.reconciliation_rate == 1.0
    assert resp2.eval_metrics.continuity_ok is True
    assert resp2.chase_state.status == "COMPLETE"
    _assert_bboxes_normalized(resp2)


def test_l4_domain_risk_stress_fixture() -> None:
    rec = _make_record("test_l4_stress", "eval_l4_domain_risk.pdf", "pdf", "L4")
    resp = run_analysis(rec)

    assert resp.verdict == "FLAGGED: DOMAIN RISK"
    assert resp.risk_score >= 65
    by_layer = {ly.layer: ly for ly in resp.layers}
    assert by_layer["L1_PDF"].status == "pass"
    assert by_layer["L3_MATH"].status == "pass"
    assert by_layer["L4_DOMAIN"].status == "flag"
    titles = " ".join(a.title.lower() for a in by_layer["L4_DOMAIN"].anomalies)
    assert "sunday" in titles
    assert "round" in titles
    assert "mca" in titles
    _assert_bboxes_normalized(resp)


def test_copy_move_clone_detection() -> None:
    rec = _make_record("test_copy_move", "eval_copy_move_clone.jpg", "image", "CM")
    resp = run_analysis(rec)

    by_layer = {ly.layer: ly for ly in resp.layers}
    assert by_layer["L1_PDF"].status == "na"
    assert by_layer["L2_VISUAL"].status == "flag"
    assert len(resp.copy_move_pairs) >= 1, f"Expected copy-move clone pair, got none: {by_layer['L2_VISUAL']}"
    # Cloning a deposit cell also breaks the Decimal running balance, so fusion returns TAMPERING (or VISUAL SPLICE)
    assert resp.verdict in ("FLAGGED: VISUAL SPLICE", "FLAGGED: TAMPERING")
    _assert_bboxes_normalized(resp)
