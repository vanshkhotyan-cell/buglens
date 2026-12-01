"""Unit tests for offline-safe math image scanner and OCR text normalizer."""

from __future__ import annotations

import io
from PIL import Image

from buglens.ocr_scanner import normalize_math_text, scan_math_image, split_question_and_attempt


def test_normalize_unicode_math_symbols():
    assert normalize_math_text("Simplify: 2 + 3 × 4 − (1 ÷ 1)") == "Simplify: 2 + 3 * 4 - (1 / 1)"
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
