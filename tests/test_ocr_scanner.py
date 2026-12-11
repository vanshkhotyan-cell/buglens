"""Unit tests for offline-safe math image scanner and OCR text normalizer."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from buglens.ocr_scanner import (
    format_scan_confidence,
    normalize_math_text,
    scan_math_image,
    split_question_and_attempt,
)


def test_normalize_unicode_math_symbols():
    assert normalize_math_text("Simplify: 2 + 3 × 4 − (1 ÷ 1)") == "2 + 3 * 4 - (1 / 1)"
    assert normalize_math_text("Simplify 2 + 3 × 4") == "2 + 3 * 4"
    assert normalize_math_text("(x + 3)²") == "(x + 3)^2"


def test_split_question_and_attempt():
    assert split_question_and_attempt("1/2 + 1/3 = 2/5") == ("1/2 + 1/3", "2/5")
    assert split_question_and_attempt("Question: 2 + 3*4\nAttempt: 20") == ("2 + 3*4", "20")
    assert split_question_and_attempt("x + 5 = 12") == ("x + 5 = 12", "")


def test_scan_math_image_graceful_offline():
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), color=(255, 255, 255)).save(buf, format="PNG")
    res = scan_math_image(buf.getvalue(), filename="scan_1/2 + 1/3 = 2/5.png")
    assert res.question == "1/2 + 1/3"
    assert res.attempt == "2/5"
    assert res.backend == "filename-hint"
    assert res.confidence == 0.72
    assert res.confidence_kind == "filename-heuristic"
    assert "filename" in res.uncertainty_note.lower()
    assert format_scan_confidence(res) == "72% (filename-heuristic)"

    plain = scan_math_image(buf.getvalue(), filename="photo.png")
    assert plain.backend == "manual-verify-ready"
    assert plain.confidence == 0.0
    assert plain.confidence_kind == "no-ocr-extracted"
    assert format_scan_confidence(plain) == "0% (no-ocr-extracted)"


def test_ocr_apply_scanned_text_updates_source_and_inputs(monkeypatch):
    from streamlit.delta_generator import DeltaGenerator

    buf = io.BytesIO()
    Image.new("RGB", (64, 32), color=(255, 255, 255)).save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    class _FakeUpload:
        name = "scan_2/3 + 1/4 = 3/7.png"

        def getvalue(self) -> bytes:
            return raw_bytes

    orig_uploader = DeltaGenerator.file_uploader

    def fake_uploader(self, *args, **kwargs):
        if kwargs.get("key") == "scan_up":
            return _FakeUpload()
        return orig_uploader(self, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "file_uploader", fake_uploader)

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    ui = AppTest.from_file(str(app_path), default_timeout=15).run()
    ui.radio(key="page").set_value("AI Tutor").run()
    ui.radio(key="input_source").set_value("Type Your Own Question").run()
    ui.text_input(key="input_custom").set_value("9 + 9").run()
    ui.text_input(key="input_attempt").set_value("99").run()

    ui.radio(key="input_source").set_value("Scan Question & Attempt (Camera / Photo)").run()
    assert not ui.exception
    assert any("filename-heuristic" in c.value for c in ui.caption)
    assert any("Heuristic filename parse" in w.value for w in ui.warning)

    next(b for b in ui.button if b.label == "Apply Scanned Text").click().run()
    assert not ui.exception
    assert ui.session_state["source"] == "Type Your Own Question"
    assert ui.radio(key="input_source").value == "Type Your Own Question"
    assert ui.text_input(key="input_custom").value == "2/3 + 1/4"
    assert ui.text_input(key="input_attempt").value == "3/7"
