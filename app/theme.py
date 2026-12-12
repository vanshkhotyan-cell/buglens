from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

_CSS = """
<style>
:root {
  --bl-bg: #0b1020;
  --bl-surface: #121a30;
  --bl-border: rgba(148, 163, 184, 0.22);
  --bl-text: #e2e8f0;
  --bl-muted: #94a3b8;
  --bl-accent: #14b8a6;
  --bl-bug: #f59e0b;
  --bl-err: #ef4444;
  --bl-radius: 14px;
  --bl-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.bl-light {
  --bl-bg: #f8fafc;
  --bl-surface: #ffffff;
  --bl-border: rgba(15, 23, 42, 0.14);
  --bl-text: #0f172a;
  --bl-muted: #475569;
  --bl-accent: #0f766e;
  --bl-bug: #b45309;
  --bl-err: #b91c1c;
}
.stApp {
  background: var(--bl-bg) !important;
  color: var(--bl-text) !important;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif !important;
  font-size: 15px !important;
}
.block-container {
  max-width: 1100px !important;
  padding-top: 16px !important;
  padding-bottom: 32px !important;
}
h1 { font-size: 30px !important; line-height: 1.2 !important; letter-spacing: -0.01em; }
h2, h3 { font-size: 19px !important; line-height: 1.3 !important; }
code, .bl-mono { font-family: var(--bl-mono) !important; }
button[kind="primary"], [data-testid="baseButton-primary"] {
  background: var(--bl-accent) !important;
  color: #042f2e !important;
  border: 1px solid var(--bl-accent) !important;
  border-radius: 10px !important;
}
button:focus-visible, input:focus-visible, select:focus-visible {
  outline: 2px solid var(--bl-accent) !important;
  outline-offset: 2px !important;
}
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--bl-surface) !important;
  border: 1px solid var(--bl-border) !important;
  border-radius: var(--bl-radius) !important;
}
.bl-strip {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  margin: 8px 0 16px 0; font-size: 12px; font-family: var(--bl-mono);
  color: var(--bl-muted);
}
.bl-chip {
  padding: 2px 8px; border-radius: 999px;
  border: 1px solid var(--bl-border); background: var(--bl-surface);
}
[data-testid="stMarkdownContainer"] > div,
[data-testid="stVerticalBlockBorderWrapper"] {
  background-image: none !important;
}
</style>
"""


def apply_theme(theme_name: str = "Dark") -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    if theme_name == "Light":
        st.markdown(
            '<div class="bl-light" style="display:none"></div>',
            unsafe_allow_html=True,
        )


def render_status_strip(seed: int, demo_turns: list | None) -> None:
    passed = "—"
    p = ROOT / "reports" / "test_status.json"
    if p.is_file():
        try:
            passed = str(json.loads(p.read_text(encoding="utf-8")).get("passed", "—"))
        except Exception:
            passed = "—"
    n_demo = len(demo_turns) if demo_turns else 0
    st.markdown(
        '<div class="bl-strip">'
        f'<span class="bl-chip">pytest: {passed} passed</span>'
        f'<span class="bl-chip">seed={seed}</span>'
        '<span class="bl-chip">Offline</span>'
        f'<span class="bl-chip">Demo: {n_demo}/3</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_judge_stepper(
    has_attempt: bool,
    has_evidence: bool,
    has_diagnosis: bool,
    policy_action: str | None,
) -> None:
    steps = [
        ("1. Attempt", has_attempt),
        ("2. Evidence", has_evidence),
        ("3. Diagnosis", has_diagnosis),
        (f"4. Policy ({policy_action or 'pending'})", bool(policy_action)),
    ]
    cols = st.columns(4)
    for col, (label, done) in zip(cols, steps):
        bg = "rgba(20,184,166,0.22)" if done else "transparent"
        bd = "#14b8a6" if done else "rgba(148,163,184,0.3)"
        prefix = "✓ " if done else "○ "
        col.markdown(
            f'<div style="padding:6px 10px;border-radius:10px;border:1px solid {bd};'
            f'background:{bg};font-size:13px;font-family:var(--bl-mono)">{prefix}{label}</div>',
            unsafe_allow_html=True,
        )
