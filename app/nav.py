from __future__ import annotations

import streamlit as st

PRIMARY_NAV = (
    ("Overview", "Overview", None),
    ("Tutor", "AI Tutor", None),
    ("Judge Console", "Judge Console", None),
    ("Evidence", "Overview", "Evidence"),
    ("My Progress", "My Progress", None),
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


def render_top_nav(s: dict) -> None:
    qp = str(st.query_params.get("page", "")).strip().lower()
    if qp in _SLUG_TO_LABEL and not s.get("_qp_applied"):
        pg, cv = _BY_LABEL[_SLUG_TO_LABEL[qp]]
        s["page"] = pg
        s["custom_view"] = cv
        s["_qp_applied"] = True

    cur = _current_label(s)
    pick = st.segmented_control(
        "Primary navigation",
        _LABELS,
        default=cur,
        label_visibility="collapsed",
        key="top_primary_nav",
    )
    if pick and pick != cur:
        pg, cv = _BY_LABEL[pick]
        s["page"] = pg
        s["custom_view"] = cv
        st.query_params["page"] = pick.lower().replace(" ", "_")
        st.rerun()
