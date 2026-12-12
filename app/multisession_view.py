from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import streamlit as st

from ui_copy import STUDENT_BUG_NAMES, bug_label, fmt_ist

IST = ZoneInfo("Asia/Kolkata")
FAMILIES = (
    "fraction_add",
    "binomial_expand",
    "operator_precedence",
    "unary_minus_distrib",
    "transposition_sign",
)


def _norm_family(raw: object) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    if s in FAMILIES:
        return s
    low = s.lower()
    for fam in FAMILIES:
        if fam in low or STUDENT_BUG_NAMES.get(fam, "").lower() == low:
            return fam
    return None


def summarize_bkt_history(events: list, active_risk: dict[str, float]) -> list[dict]:
    traces: dict[str, list[bool]] = {f: [] for f in FAMILIES}
    for ev in events or []:
        fam = _norm_family(
            getattr(ev, "bug_id", None)
            or getattr(ev, "family", None)
            or getattr(ev, "misconception", None)
        )
        if not fam:
            continue
        solved = bool(getattr(ev, "resolved", False) or getattr(ev, "correct", False))
        traces[fam].append(solved)

    now_ist = datetime.now(IST)
    rows: list[dict] = []
    for fam in FAMILIES:
        p_held = float(active_risk.get(fam, 0.5))
        seq = traces[fam]
        saw_bug = any(not ok for ok in seq)
        saw_fix = any(ok for ok in seq)
        if not seq:
            state = "held" if p_held >= 0.65 else "unobserved"
            days = 1 if p_held >= 0.65 else 3
        elif saw_bug and saw_fix and not seq[-1]:
            state = "relapse"
            days = 1
        elif seq[-1] and p_held < 0.35:
            state = "resolved"
            days = 7
        else:
            state = "held"
            days = 2
        due = (now_ist + timedelta(days=days)).strftime("%d %b %Y")
        rows.append(
            {
                "Topic": bug_label(fam),
                "State": state,
                "P(held)": round(p_held, 3),
                "Events": len(seq),
                "Next review (IST)": due,
            }
        )
    return rows


def render_multisession_panel(db, learner) -> None:
    st.subheader("Cross-session BKT tracker")
    st.caption(
        "Prior P(held) shifts the next diagnosis: higher P(held) lowers how much new evidence "
        "is needed to cross τ."
    )

    c1, c2 = st.columns([1.4, 2.6])
    st.session_state.setdefault("ms_demo_active", False)
    if c1.button("Reload synthetic demo learner", key="ms_load_demo"):
        st.session_state["ms_demo_active"] = True
        st.rerun()
    if st.session_state.get("ms_demo_active"):
        c2.info(
            "Synthetic demo learner (5 sessions, seed=7). Sign in via Account & Role to save progress."
        )
        demo_sessions = [
            {
                "Session": 1,
                "Fraction Addition": 0.78,
                "Distributing Negative Signs": 0.62,
                "Event": "held (3/7)",
            },
            {
                "Session": 2,
                "Fraction Addition": 0.54,
                "Distributing Negative Signs": 0.60,
                "Event": "probe + teach",
            },
            {
                "Session": 3,
                "Fraction Addition": 0.29,
                "Distributing Negative Signs": 0.44,
                "Event": "resolved",
            },
            {
                "Session": 4,
                "Fraction Addition": 0.61,
                "Distributing Negative Signs": 0.35,
                "Event": "relapse (5/9)",
            },
            {
                "Session": 5,
                "Fraction Addition": 0.24,
                "Distributing Negative Signs": 0.28,
                "Event": "resolved · due +7d",
            },
        ]
        st.line_chart(
            demo_sessions,
            x="Session",
            y=["Fraction Addition", "Distributing Negative Signs"],
        )
        st.dataframe(demo_sessions, use_container_width=True, hide_index=True)

    prior = db.prior(learner)
    active = dict(getattr(prior, "active", {}) or {})
    events = list(db.history(learner) or [])
    rows = summarize_bkt_history(events, active)
    st.dataframe(rows, use_container_width=True, hide_index=True)
    if events:
        last_ts = getattr(events[-1], "created_at", None) or getattr(events[-1], "timestamp", None)
        st.caption(f"Latest recorded observation: {fmt_ist(last_ts)}")
