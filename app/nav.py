from __future__ import annotations

import re
from pathlib import Path

import streamlit as st


def _read_const(name: str, fallback: str) -> str:
    app_path = Path(__file__).resolve().parent / "streamlit_app.py"
    try:
        src = app_path.read_text(encoding="utf-8")
    except Exception:
        return fallback
    m = re.search(rf'(?m)^\s*{name}\s*=\s*["\']([^"\']+)["\']', src)
    return m.group(1) if m else fallback


_TUTOR = _read_const("TUTOR", "AI Tutor")
_JUDGE = _read_const("JUDGE", "Judge Console")
_PROGRESS = _read_const("PROGRESS", "My Progress")

PRIMARY_NAV = (
    ("Overview", "Overview", None),
    ("Tutor", _TUTOR, None),
    ("Judge Console", _JUDGE, None),
    ("Evidence", "Overview", "Evidence"),
    ("My Progress", _PROGRESS, None),
)
_LABELS = [item[0] for item in PRIMARY_NAV]
_BY_LABEL = {lbl: (pg, cv) for lbl, pg, cv in PRIMARY_NAV}
_SLUG_TO_LABEL = {
    "overview": "Overview",
    "tutor": "Tutor",
    "judge": "Judge Console",
    "judge_console": "Judge Console",
    "evidence": "Evidence",
    "progress": "My Progress",
    "my_progress": "My Progress",
}


def _current_label(s: dict) -> str:
    if s.get("custom_view") == "Evidence":
        return "Evidence"
    page = s.get("page", "Overview")
    for lbl, pg, cv in PRIMARY_NAV:
        if cv is None and pg == page:
            return lbl
    return "Overview"


def _on_top_nav_change() -> None:
    pick = st.session_state.get("top_primary_nav")
    if pick not in _BY_LABEL:
        return
    pg, cv = _BY_LABEL[pick]
    st.session_state["page"] = pg
    if cv is None:
        st.session_state["custom_view"] = None
    else:
        st.session_state["custom_view"] = cv
    st.query_params["page"] = pick.lower().replace(" ", "_")


def render_top_nav(s: dict) -> None:
    qp = str(st.query_params.get("page", "")).strip().lower()
    if qp in _SLUG_TO_LABEL and not s.get("_qp_applied"):
        s["_qp_applied"] = True
        pick = _SLUG_TO_LABEL[qp]
        pg, cv = _BY_LABEL[pick]
        s["custom_view"] = cv
        if "page" not in s:
            s["page"] = pg

    cur = _current_label(s)
    st.segmented_control(
        "Primary navigation",
        _LABELS,
        default=cur,
        label_visibility="collapsed",
        key="top_primary_nav",
        on_change=_on_top_nav_change,
    )
