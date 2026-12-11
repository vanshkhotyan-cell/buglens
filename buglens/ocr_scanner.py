"""Offline-safe math image scanner and algebraic OCR normalizer for BugLens."""

from __future__ import annotations

from dataclasses import dataclass
import io
import logging
import re

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScanResult:
    question: str
    attempt: str
    raw_text: str
    backend: str
    confidence: float
    confidence_kind: str = "uncalibrated"
    uncertainty_note: str = ""


_UNICODE_REPLACEMENTS = {
    "×": "*",
    "⋅": "*",
    "·": "*",
    "÷": "/",
    "−": "-",
    "–": "-",
    "—": "-",
    "²": "^2",
    "³": "^3",
    "⁴": "^4",
    "½": "1/2",
    "⅓": "1/3",
    "⅔": "2/3",
    "¼": "1/4",
    "¾": "3/4",
    "≠": "!=",
    "≈": "=",
}


def normalize_math_text(text: str) -> str:
    """Normalize OCR output into clean BugLens AST-compatible algebraic text."""
    cleaned = text.strip()
    for src, dst in _UNICODE_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)
    cleaned = re.sub(
        r"(?i)^\s*(q(uestion)?|problem|solve|simplify|evaluate)\s*[:.\-]?\s*",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_question_and_attempt(raw_text: str) -> tuple[str, str]:
    """Split scanned text into (question, student_attempt) when both are present."""
    lines = [normalize_math_text(ln) for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        q = re.sub(r"(?i)^\s*(q|question)\s*[:\-]\s*", "", lines[0]).strip()
        a = re.sub(r"(?i)^\s*(ans(wer)?|attempt|student)\s*[:\-]\s*", "", lines[1]).strip()
        return q, a

    single = lines[0] if lines else ""
    if "=" in single:
        parts = [p.strip() for p in single.split("=") if p.strip()]
        if len(parts) == 2:
            lhs, rhs = parts
            if any(ch.isalpha() for ch in lhs) and not any(ch.isalpha() for ch in rhs):
                return f"{lhs} = {rhs}", ""
            return lhs, rhs
        if len(parts) >= 3:
            return parts[0], parts[-1]
    return single, ""


def _run_optional_ocr(image: Image.Image) -> tuple[str, str, float, str, str]:
    """Try lightweight local OCR engines in order without hard failing if absent."""
    try:
        import pytesseract  # type: ignore

        gray = ImageOps.autocontrast(ImageOps.grayscale(image))
        txt = pytesseract.image_to_string(gray, config="--psm 6")
        if txt and txt.strip():
            return (
                txt.strip(),
                "tesseract-local",
                0.88,
                "uncalibrated-default",
                "Backend fixed default (not per-character OCR certainty); verify symbols before applying.",
            )
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Optional pytesseract OCR unavailable: %s", exc)

    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        engine = RapidOCR()
        result, _ = engine(np.array(image.convert("RGB")))
        if result:
            txt = "\n".join(item for item in result if len(item) >= 2)
            if txt.strip():
                return (
                    txt.strip(),
                    "rapidocr-onnx",
                    0.91,
                    "uncalibrated-default",
                    "Backend fixed default (not per-character OCR certainty); verify symbols before applying.",
                )
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Optional RapidOCR unavailable: %s", exc)

    return (
        "",
        "manual-verify-ready",
        0.0,
        "no-ocr-extracted",
        "No local OCR engine extracted text; enter or verify question and attempt manually.",
    )


def format_scan_confidence(result: ScanResult) -> str:
    """Return an honest summary label distinguishing real scores from placeholders."""
    if result.confidence <= 0.0:
        return f"0% ({result.confidence_kind})"
    return f"{result.confidence:.0%} ({result.confidence_kind})"


def scan_math_image(image_bytes: bytes, filename: str = "") -> ScanResult:
    """Decode an uploaded/camera image, extract math text, and split question vs attempt."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)

    raw_text, backend, conf, conf_kind, note = _run_optional_ocr(img)
    if not raw_text and filename:
        stem = filename.rsplit(".", 1)[0].replace("_", " ")
        candidate = re.sub(r"(?i)^(scan|img|photo|question|capture)[\s\-_]*", "", stem).strip()
        if any(op in candidate for op in ["+", "-", "*", "/", "=", "^", "(", ")"]):
            raw_text = candidate
            backend = "filename-hint"
            conf = 0.72
            conf_kind = "filename-heuristic"
            note = (
                "Heuristic filename parse only (no visual OCR ran); "
                "verify the extracted question and attempt before applying."
            )

    q, a = split_question_and_attempt(raw_text)
    return ScanResult(
        question=q,
        attempt=a,
        raw_text=raw_text,
        backend=backend,
        confidence=conf,
        confidence_kind=conf_kind,
        uncertainty_note=note,
    )
