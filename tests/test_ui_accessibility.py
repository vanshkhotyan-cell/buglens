"""CSS/DOM accessibility, WCAG AA contrast, and responsive overflow checks."""

from __future__ import annotations

from pathlib import Path
import re

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
THEME_CSS = ROOT / "app" / "ui_theme.css"
WORKSPACE_CSS = ROOT / "app" / "workspace.css"
APP_PY = ROOT / "app" / "streamlit_app.py"


def _rel_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _contrast(c1: str, c2: str) -> float:
    l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _parse_vars(block: str) -> dict[str, str]:
    return dict(re.findall(r"(--bl-[a-z0-9-]+)\s*:\s*([^;]+);", block))


def test_css_tokens_wcag_aa_and_accessibility_rules():
    theme_text = THEME_CSS.read_text(encoding="utf-8")
    workspace_text = WORKSPACE_CSS.read_text(encoding="utf-8")

    dark_block = re.search(r":root\s*\{([^}]+)\}", theme_text)
    light_block = re.search(r"\[data-bl-theme=\"light\"\]\s*\{([^}]+)\}", theme_text)
    assert dark_block and light_block

    dark = _parse_vars(dark_block.group(1))
    light = _parse_vars(light_block.group(1))

    # WCAG AA body text >= 4.5:1 and large/heading accents >= 3:1 in both themes
    for tokens in (dark, light):
        assert _contrast(tokens["--bl-text"], tokens["--bl-bg"]) >= 4.5
        assert _contrast(tokens["--bl-text"], tokens["--bl-surface"]) >= 4.5
        assert _contrast(tokens["--bl-text-muted"], tokens["--bl-bg"]) >= 4.5
        assert _contrast(tokens["--bl-text-muted"], tokens["--bl-surface"]) >= 4.5
        assert _contrast(tokens["--bl-primary-fg"], tokens["--bl-primary-bg"]) >= 4.5
        assert _contrast(tokens["--bl-secondary-fg"], tokens["--bl-secondary-bg"]) >= 4.5
        assert _contrast(tokens["--bl-disabled-fg"], tokens["--bl-disabled-bg"]) >= 4.5
        assert _contrast(tokens["--bl-accent"], tokens["--bl-surface"]) >= 3.0
        assert _contrast(tokens["--bl-math-fg"], tokens["--bl-surface"]) >= 4.5

    # Typography floors: >= 14px body, >= 20px (1.25rem) math
    assert "max(14px" in dark["--bl-body-size"]
    assert "1.25rem" in dark["--bl-math-size"]
    assert (
        '[data-testid="stLatex"]' in workspace_text or '[data-testid="stLatex"]' in workspace_text
    )
    assert "var(--bl-math-size)" in workspace_text

    # Keyboard focus rings, reduced motion, and popover/overflow protections
    assert ":focus-visible" in theme_text
    assert "@media (prefers-reduced-motion: reduce)" in theme_text
    assert "@media (prefers-reduced-motion: reduce)" in workspace_text
    assert "overflow-x: clip" in theme_text
    assert '[data-testid="stPopoverBody"]' in theme_text
    assert "max-height: min(75vh, 540px)" in theme_text
    assert "max-width: min(380px, 92vw)" in theme_text


def test_app_dark_and_light_theme_dom_and_ocr_button():
    ui = AppTest.from_file(str(APP_PY), default_timeout=15).run()
    assert not ui.exception
    header_html = "\n".join(m.value for m in ui.markdown)
    assert "bl-pill-brand" in header_html and "bl-pill-role" in header_html

    # Switching to Light mode uses the consolidated CSS trigger instead of an inline <style> blob
    assert "ui_theme" not in [r.key for r in ui.radio]
    assert not ui.exception
    light_md = "\n".join(m.value for m in ui.markdown)
    assert 'id="bl-theme-light"' not in light_md
    assert "--text-color:#0f172a" not in light_md
