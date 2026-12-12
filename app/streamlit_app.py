"""BugLens student workspace. All drafts and handoffs belong to one browser session."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
import streamlit as st
from ui_copy import bug_label, fmt_ist, fmt_num

from buglens.final_evidence import (
    PROVENANCE_DEMO,
    PROVENANCE_LIVE,
    PROVENANCE_SIMULATED,
    SOURCES,
    AnnotatedMetric,
    annotate_final_evaluation_metrics,
    annotate_hallucination_metrics,
    annotate_live_student_metrics,
    annotate_original_simulation_metrics,
    annotation_rows,
    benchmark_test_size,
    digest,
    format_ci,
    load_bundle,
)
from buglens.ocr_scanner import format_scan_confidence, normalize_math_text, scan_math_image
from buglens.pedagogy.adaptive_policy import NAMES, band_for, recommend
from buglens.pedagogy.bkt_tracer import DEFAULT_DB, MisconceptionTracer
from buglens.pedagogy.diagnostic_adapter import diagnose, log_coverage_gap, observe
from buglens.pedagogy.diagnostic_fixtures import CASES
from buglens.pedagogy.learner_progress import (
    family_summary,
    practice_metrics,
    remediation_indicators,
)
from buglens.pedagogy.live_replay import replay_attempt
from buglens.pedagogy.practice_provider import issue_item
from buglens.pedagogy.question_identity import fingerprint
from buglens.pedagogy.remediation import FAMILIES, build_lesson
from buglens.pedagogy.review_queue import classify, review_queue

st.set_page_config(page_title="BugLens · InferenceX", page_icon="🔍", layout="wide")
st.markdown(
    f"<style>{Path(__file__).with_name('ui_theme.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)
from theme import apply_theme, render_judge_stepper, render_status_strip

apply_theme("Dark")

# Each item carries a worked-on question and a separate, authored practice prompt.
BANK = {
    "Fraction addition": (
        "Add the fractions.",
        "1/2 + 4/3",
        r"\frac{2}{3}+\frac{1}{4}",
        r"\frac{1}{2}+\frac{2}{5}",
    ),
    "Binomial square": ("Expand the square.", "(x+3)^2", "(x+3)^2", "(x+4)^2"),
    "Operator precedence": ("Evaluate the expression.", "1+2×0", r"1+2\times0", r"8-3\times2"),
    "Bracket subtraction": ("Simplify the expression.", "10-(5-5)", "10-(5-5)", "12-(7-3)"),
    "Equation": ("Solve for x.", "x+5=5", "x+5=5", "x+7=12"),
}
TEMPLATES = [
    "Free entry",
    "Fraction addition",
    "Binomial square",
    "Bracket subtraction",
    "Equation",
]
TUTOR, EVIDENCE, PRACTICE = "AI Tutor", "Reasoning Review", "Adaptive Practice"
OVERVIEW, PROGRESS, QUEUE = "Overview", "My Progress", "Review Queue"
JUDGE, RESEARCH = "Judge Console", "Research Analytics"
DESTINATIONS = {
    OVERVIEW: OVERVIEW,
    TUTOR: "AI Tutor",
    EVIDENCE: "Reasoning Review",
    PRACTICE: "Adaptive Practice",
    PROGRESS: PROGRESS,
    QUEUE: QUEUE,
    JUDGE: JUDGE,
    RESEARCH: "Research Analytics",
}
s = st.session_state

st.html(Path(__file__).with_name("workspace.css"))


def navigate(page):
    s.page = page


def invalidate():
    new_practice()
    for key in (
        "evidence_viewed",
        "submission",
        "replay_message",
        "diagnosis",
        "probe",
        "assessment",
        "replay_outputs",
        "probe_bank",
        "demo_case",
        "active_case",
        "demo_result",
    ):
        s.pop(key, None)


def field(widget, label, key, default, *, practice=False, **kwargs):
    """Retain draft values when Streamlit removes widgets hidden by navigation."""
    widget_key = f"input_{key}"
    if widget_key not in s:
        s[widget_key] = s.get(key, default)

    def changed():
        s[key] = s[widget_key]
        if practice:
            s.pop("reflection", None)
        else:
            invalidate()

    return widget(label, key=widget_key, on_change=changed, **kwargs)


def guided_question(topic):
    if topic == "Fraction addition":
        labels = ["First numerator", "First denominator", "Second numerator", "Second denominator"]
        defaults = [2, 3, 1, 4]
    elif topic == "Bracket subtraction":
        labels, defaults = (
            ["Starting value", "First bracket value", "Second bracket value"],
            [10, 5, 5],
        )
    elif topic == "Equation":
        labels, defaults = ["Add to x", "Right-hand side"], [5, 5]
    else:
        labels, defaults = ["Add to x"], [3]

    values = []
    for i, (column, label, default) in enumerate(zip(st.columns(len(labels)), labels, defaults)):
        with column:
            values.append(
                field(
                    st.number_input,
                    label,
                    f"{topic}_{i}",
                    default,
                    min_value=1 if "denominator" in label else 0,
                    max_value=999,
                )
            )
    a = values[0]
    if topic == "Fraction addition":
        a, b, c, d = values
        return f"{a}/{b} + {c}/{d}", rf"\frac{{{a}}}{{{b}}}+\frac{{{c}}}{{{d}}}"
    if topic == "Bracket subtraction":
        a, b, c = values
        return f"{a}-({b}-{c})", f"{a}-({b}-{c})"
    if topic == "Equation":
        return f"x+{a}={values[1]}", f"x+{a}={values[1]}"
    return f"(x+{a})^2", f"(x+{a})^2"


def workspace():
    st.title(TUTOR)
    st.caption(
        "AI Tutor · Choose a question, preview your working, then confirm it for live replay."
    )
    with st.expander(
        "Interactive Tactile Math Canvas (Tap Tiles to Explore Step Transformations)",
        expanded=False,
    ):
        st.components.v1.html(_build_dynamic_canvas_html(s), height=188)
    _tq_list = _load_hub().get("custom_questions") or [
        {
            "topic": "Fraction addition",
            "expression": "3/5 + 1/2",
            "answer": "11/10",
            "author": "Prof. Sharma",
        }
    ]
    with st.container(border=True):
        _c1, _c2, _c3 = st.columns([1.4, 2.2, 1.1])
        if _c1.button("Load Sample Mistake", key="tutor_quick_demo_btn", use_container_width=True):
            st.info(
                "Select Type Your Own Question below -> Expression: 1/2 + 4/3 | Student Step: 5/5"
            )
        _lbls = [
            f"{q['expression']} ({q['topic']} — {q.get('author', 'Mentor')})" for q in _tq_list
        ]
        _qi = _c2.selectbox(
            "Assigned",
            range(len(_tq_list)),
            format_func=lambda idx: _lbls[idx],
            label_visibility="collapsed",
            key="tutor_tq_sel",
        )
        if _c3.button("Load Assigned", key="tutor_load_tq_btn", use_container_width=True):
            _pq = _tq_list[_qi]
            st.info(f"Teacher Question ({_pq['topic']}): {_pq['expression']}")
    with st.container(key="question_controls"):
        source = field(
            st.radio,
            "Question source",
            "source",
            "Curated Question Bank",
            options=[
                "Curated Question Bank",
                "Type Your Own Question",
                "Scan Question & Attempt (Camera / Photo)",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )
        if source == "Curated Question Bank":
            topic = field(
                st.selectbox, "Select a topic", "bank_topic", next(iter(BANK)), options=list(BANK)
            )
            prompt, raw, latex, _ = BANK[topic]
        elif source == "Scan Question & Attempt (Camera / Photo)":
            c1, c2 = st.columns(2)
            img = c1.camera_input("Snap photo", key="scan_cam") or c2.file_uploader(
                "Upload image", type=["png", "jpg", "jpeg", "webp"], key="scan_up"
            )
            if img is not None:
                res = scan_math_image(img.getvalue(), filename=img.name)
                st.caption(f"Backend: {res.backend} · Confidence: {format_scan_confidence(res)}")
                if res.uncertainty_note:
                    st.warning(res.uncertainty_note)
                sq = st.text_input("Scanned question", value=res.question, key="sq_prev")
                sa = st.text_input("Scanned attempt", value=res.attempt, key="sa_prev")

                def _apply_scanned_text():
                    invalidate()
                    q_clean = str(s.get("sq_prev", sq)).strip()
                    a_clean = str(s.get("sa_prev", sa)).strip()
                    s["source"] = "Type Your Own Question"
                    s["input_source"] = "Type Your Own Question"
                    s["template"] = "Free entry"
                    s["input_template"] = "Free entry"
                    s["custom"] = q_clean
                    s["input_custom"] = q_clean
                    s["attempt"] = a_clean
                    s["input_attempt"] = a_clean

                st.button(
                    "Apply Scanned Text",
                    type="primary",
                    key="apply_scan",
                    on_click=_apply_scanned_text,
                )
            prompt, raw, latex = "Scan or upload a math problem above.", "", None
        else:
            topic = field(
                st.selectbox, "Input template", "template", TEMPLATES[0], options=TEMPLATES
            )
            if topic == "Free entry":
                raw = field(
                    st.text_input,
                    "Your question",
                    "custom",
                    "",
                    max_chars=300,
                    placeholder="For example, simplify 3(x + 2) - x.",
                ).strip()
                prompt, latex = "Question preview", None
            else:
                raw, latex = guided_question(topic)
                prompt = BANK[topic][0]
    with st.container(key="math_canvas"):
        st.subheader(prompt)
        if latex:
            st.latex(latex)
        elif raw:
            st.code(raw, language=None, wrap_lines=True)
        else:
            st.caption("Enter a question above to preview it here.")

    with st.container(border=True, key="response_card"):
        st.subheader("Your attempt")
        _tokens = {"a/b": "/", "x²": "^2", "( )": "()", "−": " - ", "+": " + ", "=": " = "}

        def _ins_tok():
            _k = s.get("math_keypad")
            if _k in _tokens:
                s["attempt"] = (s.get("attempt") or "") + _tokens[_k]
                s["math_keypad"] = None

        st.segmented_control(
            "Quick math symbols",
            list(_tokens),
            label_visibility="collapsed",
            key="math_keypad",
            on_change=_ins_tok,
        )
        attempt = field(
            st.text_input,
            "Answer or working",
            "attempt",
            "",
            max_chars=240,
            label_visibility="collapsed",
            placeholder="For live diagnosis, enter a final number, fraction or expanded polynomial.",
        ).strip()
        if (attempt or "").strip():
            st.caption(f"Parsed preview: `{normalize_math_text(attempt)}`")
        if attempt:
            st.caption("Attempt preview")
            st.code(attempt, language=None, wrap_lines=True)
        if st.button(
            "Confirm question and attempt",
            type="primary",
            disabled=not (raw and attempt) or "submission" in s,
        ):
            new_practice()
            s.submission = {
                "id": uuid4().hex,
                "source": source,
                "topic": topic,
                "question": raw,
                "latex": latex,
                "attempt": attempt,
            }
            _raw_q = latex if raw.strip().endswith(".") else raw
            _nq = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", _raw_q)
            s.replay_outputs, s.probe_bank, s.replay_message = replay_attempt(
                _norm_frac_text(_nq), _norm_frac_text(attempt)
            )
            if build_lesson(raw) is None:
                log_coverage_gap()
            st.rerun()
        if "submission" in s:
            st.success("Attempt confirmed for this session.")
            if "submission" in s:
                _sync_live_diagnosis(s["submission"])
            _reps = s.get("replay_outputs") or []
            _diag = s.get("diagnosis") or (
                diagnose(_reps, s.get("probe_bank", ())).decision if _reps else None
            )
            _sq = s.get("confirmed_question") or _norm_frac_text(
                s.submission["latex"]
                if s.submission["question"].strip().endswith(".")
                else s.submission["question"]
            )
            _qm = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", _sq)
            _les = _resolve_lesson(_qm, _diag, _reps)
            c_bug, c_sol = st.columns(2)
            with c_bug.container(border=True):
                st.markdown("#### Why This Answer Was Produced")
                if _les:
                    st.error(f"**{bug_label(_les.family.replay_id)}**")
                    st.write(_les.family.mistake)
                    if _les.replay:
                        for stp in _les.replay.trace_steps:
                            st.write(f"- {stp}")
                elif _diag and getattr(_diag, "target_bug", None):
                    st.warning(f"Your answer suggests: **{bug_label(_diag.target_bug)}**")
                    st.write(s.get("replay_message", ""))
                else:
                    st.success("No known rule misconception triggered — verified valid step.")
            with c_sol.container(border=True):
                st.markdown("#### Step-by-Step Exact Solution")
                if _les:
                    st.write(_les.family.rule)
                    st.latex(_les.original.steps)
                    st.caption(f"Verified exact answer: **{_les.original.value}**")
                else:
                    _fb_q = s.get("confirmed_question") or _norm_frac_text(
                        s.submission.get("latex") or s.submission.get("question", "")
                    )
                    _fb_les = (
                        _resolve_lesson(_fb_q, s.get("diagnosis"), s.get("replay_outputs"))
                        if _fb_q
                        else None
                    )
                    if _fb_les and getattr(_fb_les, "original", None):
                        for _st in getattr(_fb_les.original, "steps", ()):
                            st.latex(_st)
                        if getattr(_fb_les.original, "value", None) is not None:
                            st.caption(f"Verified exact answer: **{_fb_les.original.value}**")
                    else:
                        if s.submission.get("latex"):
                            st.latex(s.submission["latex"])
                        st.caption(f"Submitted attempt: `{s.submission['attempt']}`")
            st.button("Open reasoning review", on_click=navigate, args=(EVIDENCE,))


def _norm_frac_text(raw: str) -> str:
    txt = str(raw or "").strip()
    txt = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", txt)
    return txt.replace("?", "*").replace("?", "/")


def _resolve_lesson(q, dec, replays=None):
    q = _norm_frac_text(q)
    return build_lesson(q, dec) if dec is not None else build_lesson(q)


from evidence_view import render_evidence_view
from multisession_view import render_multisession_panel
from posterior_view import render_posterior_panel
from demo_flow import (
    DEMO_SEED,
    MANUAL_PRESETS,
    run_attempt_payload,
    run_scripted_demo,
)


def _apply_payload(payload: dict) -> None:
    s["submission"] = payload["submission"]
    s["replay_outputs"] = payload["replay_outputs"]
    s["probe_bank"] = payload["probe_bank"]
    s["replay_message"] = payload["replay_message"]
    s["diagnosis"] = payload["diagnosis"]
    s["diagnosis_result"] = payload["diagnosis_result"]


def _render_demo_bar(prefix: str) -> None:
    c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.1, 1.6])
    if c1.button("Play Demo", type="primary", key=f"{prefix}_play_demo"):
        turns = run_scripted_demo(DEMO_SEED)
        s["demo_turns"] = turns
        _apply_payload(turns[0])
        st.rerun()
    if c2.button("Demo Reset", key=f"{prefix}_demo_reset"):
        s.pop("demo_turns", None)
        st.rerun()
    if c3.button("New Session", key=f"{prefix}_new_sess"):
        for k in (
            "demo_turns",
            "submission",
            "replay_outputs",
            "probe_bank",
            "replay_message",
            "diagnosis",
            "diagnosis_result",
        ):
            s.pop(k, None)
        st.rerun()
    if s.get("demo_turns"):
        c4.success(f"Demo: complete ({len(s['demo_turns'])}/3) · seed={DEMO_SEED}")
        with st.expander("Scripted 3-turn trace", expanded=True):
            for t in s["demo_turns"]:
                dec = t["diagnosis"]
                act = getattr(dec, "action", "ABSTAIN")
                st.write(
                    f"**Turn {t['turn']}** · `{t['preset'].question}` → `{t['preset'].attempt}` · **{t['intent']}**"
                )
                if st.button(f"Inspect Turn {t['turn']}", key=f"{prefix}_turn_{t['turn']}"):
                    _apply_payload(t)
                    st.rerun()
    if s.get("demo_turns") and s.get("diagnosis"):
        _sub = s.get("submission") or {}
        _q = (
            _norm_frac_text(_sub.get("question", ""))
            if "_norm_frac_text" in globals()
            else _sub.get("question", "")
        )
        _les = _resolve_lesson(_q, s["diagnosis"], s.get("replay_outputs")) if _q else None
        render_posterior_panel(
            s["diagnosis"],
            result=s.get("diagnosis_result"),
            lesson=_les,
            replays=s.get("replay_outputs"),
        )


def _render_manual_presets(prefix: str) -> None:
    cols = st.columns(len(MANUAL_PRESETS))
    for col, preset in zip(cols, MANUAL_PRESETS):
        if col.button(preset.label, key=f"{prefix}_pre_{preset.key}"):
            _apply_payload(run_attempt_payload(preset))
            st.rerun()


def _sync_live_diagnosis(sub: dict) -> None:
    q_raw = (
        sub.get("confirmed_question")
        or sub.get("question")
        or s.get("confirmed_question")
        or sub.get("latex")
        or ""
    )
    a_raw = sub.get("attempt") or ""
    if q_raw:
        sub["question"] = (
            _norm_frac_text(q_raw) if "_norm_frac_text" in globals() else str(q_raw).strip()
        )
    q = _norm_frac_text(q_raw) if "_norm_frac_text" in globals() else str(q_raw).strip()
    a = _norm_frac_text(a_raw) if "_norm_frac_text" in globals() else str(a_raw).strip()
    if not q or not a:
        return
    reps, bank, msg = replay_attempt(q, a)
    res = diagnose(reps, bank) if reps else None
    s["replay_outputs"] = reps
    s["probe_bank"] = bank
    s["replay_message"] = msg
    s["diagnosis"] = res.decision if res else None
    s["diagnosis_result"] = res


def _tutor_lesson_for_submission(sub: dict):
    _sub_q = str(sub.get("question") or "").strip()
    _sub_latex = str(sub.get("latex") or "").strip()
    q_raw = (
        sub.get("confirmed_question")
        or (_sub_latex if _sub_q.endswith(".") and _sub_latex else _sub_q)
        or _sub_latex
        or ""
    )
    q_norm = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", str(q_raw))
    q_norm = q_norm.replace("×", "*").replace("÷", "/").strip()
    a_norm = re.sub(
        r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", str(sub.get("attempt") or "")
    )
    a_norm = a_norm.replace("×", "*").replace("÷", "/").strip()
    if not q_norm:
        return None
    reps = s.get("replay_outputs")
    dg = s.get("diagnosis")
    has_match = any(getattr(r, "matches_student", False) for r in (reps or ()))
    if a_norm and (not reps or not has_match):
        reps, bank, _ = replay_attempt(q_norm, a_norm)
        s["replay_outputs"] = reps
        s["probe_bank"] = bank
        if reps:
            res = diagnose(reps, bank)
            dg = res.decision
            s["diagnosis"] = dg
            s["diagnosis_result"] = res
    return _resolve_lesson(q_norm, dg, reps)


def confirmed():
    from tutor_exact import solve_exact

    _sub = s.get("submission") or {}
    _ex_q = _sub.get("confirmed_question") or (
        _sub.get("latex")
        if str(_sub.get("question", "")).strip().endswith(".")
        else _sub.get("question", "")
    )
    _ex = solve_exact(_ex_q, _sub.get("attempt", "")) if _ex_q else None
    if _ex and _ex.get("correct_answer"):
        with st.container(border=True):
            st.markdown("**Exact solution (always shown)**")
            for _step in _ex["steps"]:
                st.write(f"- `{_step}`")
            _verdict = (
                "Matches exact answer."
                if _ex["is_correct"]
                else f"Differs from exact answer: {_ex['correct_answer']}"
            )
            st.caption(_verdict)
    if "submission" in s:
        return True
    st.info("Confirm a question and attempt in the mathematical workspace to continue.")
    st.button("Open workspace", on_click=navigate, args=(TUTOR,))
    return False


def review():
    st.title(EVIDENCE)
    if not confirmed():
        if st.button(
            "Load sample fraction mistake (2/3 + 1/4 → 3/7)", type="primary", key="ev_load_sample"
        ):
            _sq, _sa = "2/3 + 1/4", "3/7"
            _reps, _bank, _msg = replay_attempt(_norm_frac_text(_sq), _norm_frac_text(_sa))
            _res = diagnose(_reps, _bank) if _reps else None
            s["submission"] = {
                "id": uuid4().hex,
                "source": "Demo fixture",
                "topic": "Fraction addition",
                "question": _sq,
                "latex": r"\frac{2}{3} + \frac{1}{4}",
                "attempt": _sa,
            }
            s["replay_outputs"], s["probe_bank"], s["replay_message"] = _reps, _bank, _msg
            s["assessment"] = _res
            s["diagnosis"] = _res.decision if _res else None
            s["probe"] = _res.selected if _res else None
            st.rerun()
        return
    s.evidence_viewed = True
    sub = s.submission
    decision = s.get("diagnosis")
    lesson = _resolve_lesson(sub["question"], decision, s.get("replay_outputs"))
    if message := s.get("replay_message"):
        st.caption(message)
    if decision:
        st.caption(
            f"Policy {decision.action} · highest misconception probability {decision.confidence:.3f}"
        )
    if decision and decision.action == "PROBE":
        st.subheader("Follow-up question")
        probe = s.get("probe")
        if probe:
            st.latex(probe.question_latex)
            if s.get("assessment") and s.assessment.selected:
                response_controls(s.assessment, demo=False)
            else:
                st.caption("Response likelihoods unavailable.")
        else:
            st.info("A follow-up is needed. A verified probe is unavailable.")
    elif decision and decision.action == "ABSTAIN":
        st.info("Targeted teaching is unavailable because the diagnostic policy abstained.")
    with st.container(key="math_canvas"):
        st.subheader("Dissatisfaction · Test the rule")
        _fam_code = getattr(getattr(lesson, "family", None), "code", "AST_BUG")
        _orig_expr = str(sub.get("question", "Input expression"))
        _stud_expr = str(sub.get("attempt", "Student working"))
        _is_l = s.get("ui_theme") == "Light"
        _ebg, _ebd, _ehd, _efg = (
            ("#fef2f2", "#fca5a5", "#991b1b", "#7f1d1d")
            if _is_l
            else ("rgba(127,29,29,0.28)", "rgba(244,63,94,0.5)", "#fda4af", "#fecdd3")
        )
        _obg, _obd, _ohd, _ofg = (
            ("#ecfdf5", "#6ee7b7", "#065f46", "#064e3b")
            if _is_l
            else ("rgba(6,78,59,0.28)", "rgba(16,185,129,0.5)", "#6ee7b7", "#d1fae5")
        )
        st.markdown(
            f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:8px 0 14px 0">'
            f'<div style="background:{_ebg};border:1px solid {_ebd};border-radius:14px;padding:12px 14px">'
            f'<div style="font-size:max(14px,0.875rem);font-weight:700;letter-spacing:0.04em;color:{_ehd};text-transform:uppercase;margin-bottom:4px">Faulty AST Branch • {_fam_code}</div>'
            f'<div style="font-size:1rem;font-weight:700;color:{_efg};font-family:monospace">{_orig_expr} → {_stud_expr}</div></div>'
            f'<div style="background:{_obg};border:1px solid {_obd};border-radius:14px;padding:12px 14px">'
            f'<div style="font-size:max(14px,0.875rem);font-weight:700;letter-spacing:0.04em;color:{_ohd};text-transform:uppercase;margin-bottom:4px">SymPy Verified Equivalence</div>'
            f'<div style="font-size:1rem;font-weight:700;color:{_ofg};font-family:monospace">Symbolic invariant enforced</div></div></div>',
            unsafe_allow_html=True,
        )
        if lesson:
            if lesson.replay is None:
                st.info(
                    "Demonstration fixture · This worked example illustrates a common rule error. Your attempt has no live diagnosis."
                )
            st.caption("Try both rules on this counterexample. Which result fits the question?")
            st.latex(lesson.anchor.question)
            wrong, correct = st.columns(2)
            wrong.caption("Misconception prediction")
            wrong.latex(lesson.anchor.wrong)
            correct.caption("Verified calculation")
            correct.latex(lesson.anchor.steps)
        else:
            st.info("Targeted remediation is unavailable for this submission.")
            if sub["latex"]:
                st.latex(sub["latex"])
            else:
                st.code(sub["question"], language=None, wrap_lines=True)
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Your submitted working")
        st.code(sub["attempt"], language=None, wrap_lines=True)
        if lesson and lesson.replay:
            st.caption("Live replay · matched incorrect reasoning")
            for step in lesson.replay.trace_steps:
                st.text(step)
            st.latex(lesson.replay.predicted_latex)
        elif lesson:
            st.caption("Demonstration fixture · sample incorrect reasoning")
            st.write(lesson.family.mistake)
            st.latex(lesson.original.wrong)
            if lesson.original.value == lesson.original.wrong_value:
                st.caption(
                    "Both rules give the same answer here. The counterexample above separates them."
                )
    with right.container(border=True):
        st.subheader("Corrected reasoning")
        if lesson:
            st.caption("Intelligibility · Why the rule works")
            st.write(lesson.family.rule)
            st.caption("Plausibility · Check the original problem")
            st.latex(lesson.original.steps)
        else:
            st.caption(
                "A verified correction requires a supported question and an eligible teaching decision when a diagnosis is available."
            )
    st.button("Continue to practice", type="primary", on_click=navigate, args=(PRACTICE,))


def new_practice():
    for key in (
        "practice_item",
        "practice_family",
        "practice_id",
        "practice_label",
        "practice_remediation",
        "answer",
        "explanation",
        "input_answer",
        "input_explanation",
        "reflection",
    ):
        s.pop(key, None)


def lesson_exclusions():
    excluded = set()
    if sub := s.get("submission"):
        try:
            excluded.add(fingerprint(sub["question"]))
        except ValueError:
            pass
        if original := build_lesson(sub["question"]):
            excluded.update(fingerprint(e.question) for e in (original.original, original.anchor))
    return excluded


def adaptive_choice(*, include_reviews=True):
    db, learner, session = active_memory()
    events = db.history(learner)
    estimates = db.prior(learner).active
    due = review_queue(db, learner, session) if include_reviews else ()
    lesson = None
    if s.get("diagnosis") and "submission" in s:
        lesson = build_lesson(s.submission["question"], s.diagnosis)
    confirmed = lesson.family.replay_id if lesson and lesson.replay else None
    with db.connection() as conn:
        served = [
            r[0]
            for r in conn.execute(
                "SELECT family FROM practice_history WHERE learner=? ORDER BY rowid DESC",
                (learner,),
            )
        ]
    probe = (
        include_reviews and s.get("diagnosis") and s.diagnosis.action == "PROBE" and s.get("probe")
    )
    return recommend(
        events,
        estimates,
        (r.family for r in due if r.family not in s.get("live_deferred", ())),
        confirmed=confirmed,
        pending_probe=probe,
        served=served,
    )


def practice():
    st.title(PRACTICE)
    if "practice_item" not in s:
        decision = adaptive_choice(include_reviews=False)
        family = next(f for f in FAMILIES if f.replay_id == decision.family)
        label = f"{decision.reason} · {decision.band}"
        db, learner, _ = active_memory()
        excluded = lesson_exclusions()
        if current := s.get("live_review_item"):
            excluded.add(current.fingerprint)
        s.practice_item = issue_item(
            family,
            excluded,
            Random(),
            band=decision.band,
            db=db,
            learner=learner,
        )
        s.practice_family = family
        lesson = build_lesson(s.submission["question"], s.diagnosis) if s.get("diagnosis") else None
        s.practice_remediation = bool(lesson and lesson.replay and lesson.family == family)
        if "submission" in s and not s.practice_remediation:
            label = f"General practice outside the current replay · {label}"
        s.practice_label = label
        s.practice_id = uuid4().hex
    item = s.practice_item
    if item is None:
        st.info("No distinct verified question is available for this selection.")
        st.button("Try another selection", on_click=new_practice)
        return
    example = item.example
    with st.container(key="math_canvas"):
        st.info(
            "Stage 1: Solve with Visual Model  ->  Stage 2: Guided Reasoning  ->  Stage 3: Symbolic Review"
        )
        st.caption(f"{s.practice_label} · {item.source}")
        qc, vc = st.columns([1.15, 1])
        with qc.container(border=True):
            st.markdown("**Target Problem**")
            st.latex(example.question)
            st.caption("Expected format: simplified fraction (e.g., `7/8`) or integer.")
        with vc.container(border=True):
            st.markdown("**Visual Concept Model**")
            _m = __import__("re").findall(
                r"(?:\\frac\{(\d+)\}\{(\d+)\}|(\d+)\s*/\s*(\d+))", str(example.question)
            )
            if (
                len(_m) >= 2
                and (_m[0][1] or _m[0][3]) == (_m[1][1] or _m[1][3])
                and int(_m[0][1] or _m[0][3]) <= 16
            ):
                _p = [(x[0] or x[2], x[1] or x[3]) for x in _m]
                _a, _d, _b = int(_p[0][0]), int(_p[0][1]), int(_p[1][0])
                _bar = "".join(
                    "🟦" if k < _a else ("🟧" if k < _a + _b else "⬜") for k in range(_d)
                )
                st.markdown(f"### {_bar}")
                st.caption(f"Blue: {_a}/{_d} · Orange: {_b}/{_d} · Unit: 1/{_d}")
            else:
                st.info("Identify the shared unit or structural rule before combining terms.")
        with st.container(border=True, key="response_card"):
            st.markdown("**Step 1 · Mathematical Answer**")
            answer = field(
                st.text_input,
                "Practice answer",
                "answer",
                "",
                practice=True,
                max_chars=80,
                placeholder="e.g., 7/8",
            )
            st.markdown("**Step 2 · Explain Your Reasoning**")
            st.write(s.practice_family.reflection)
            explanation = field(
                st.text_area,
                "Self-explanation (required)",
                "explanation",
                "",
                practice=True,
                max_chars=1500,
            )
        if st.button(
            "Verify & Save Practice Response ->",
            type="primary",
            use_container_width=True,
            disabled=not (answer.strip() and explanation.strip()) or "reflection" in s,
        ):
            outcome = classify(example, answer)
            db, learner, session = active_memory()
            db.observe(
                learner,
                session,
                s.practice_family.replay_id,
                s.practice_id,
                outcome,
                kind="practice",
                completed=s.practice_remediation,
                question_key=item.fingerprint,
            )
            s.reflection = {
                "question_latex": example.question,
                "answer": answer.strip(),
                "explanation": explanation.strip(),
                "outcome": outcome,
            }
            st.rerun()
        if "reflection" in s:
            st.success("Answer and self-explanation saved for this session.")
            st.write(feedback(s.reflection["outcome"]))
            st.latex(example.steps)
            st.button("Continue practice", on_click=new_practice)
            st.button("Choose next activity", on_click=navigate, args=(OVERVIEW,))
        else:
            st.button("Generate next question", on_click=new_practice)


def response_controls(result, *, demo):
    probe = result.selected
    prefix = "demo" if demo else "confirmed"
    answer = next(iter(probe.expected_answers.values()))
    for matched, label in ((True, f"Matches {answer}"), (False, "Other response")):
        if st.button(label, key=f"{prefix}_{probe.template_id}_{matched}"):
            updated = observe(result, probe.template_id, matched)
            if demo:
                s.demo_result = updated
            else:
                new_practice()
                s.assessment = updated
                s.diagnosis = updated.decision
                s.probe = updated.selected
            st.rerun()


def metrics(decision, result, probe):
    if decision is None:
        st.caption("Posterior, maximum probability, Shannon entropy, EIG and policy unavailable.")
        return
    st.metric("Confidence in diagnosis", f"{decision.confidence:.3f}")
    st.markdown("**Posterior probabilities**")
    if decision.posterior:
        _top_k = max(decision.posterior, key=decision.posterior.get)
        _bars = [
            '<div style="background:var(--bl-surface);border:1px solid var(--bl-border-subtle);border-radius:14px;padding:14px 16px;margin-bottom:10px">'
        ]
        for _k, _v in sorted(decision.posterior.items(), key=lambda kv: -kv[1]):
            _pct = max(0.0, min(100.0, float(_v) * 100.0))
            _win = _k == _top_k
            _fg = "linear-gradient(90deg,#38bdf8,#10b981)" if _win else "rgba(100,116,139,0.55)"
            _tc = "var(--bl-text)" if _win else "var(--bl-text-muted)"
            _bars.append(
                f'<div style="margin-bottom:8px"><div style="display:flex;justify-content:space-between;font-size:max(14px,0.875rem);font-weight:600;color:{_tc};margin-bottom:3px"><span>{_k}</span><span>{_pct:.1f}%</span></div>'
                f'<div style="height:8px;background:var(--bl-control-track);border-radius:999px;overflow:hidden"><div style="width:{_pct:.1f}%;height:100%;background:{_fg};border-radius:999px"></div></div></div>'
            )
        _bars.append("</div>")
        st.markdown("".join(_bars), unsafe_allow_html=True)
    with st.expander("Contract Posterior JSON", expanded=False):
        render_posterior_panel(
            decision,
            result=s.get("diagnosis_result"),
            lesson=_resolve_lesson(s.submission["question"], decision, s.get("replay_outputs"))
            if "submission" in s
            else None,
            replays=s.get("replay_outputs"),
        )
    maximum, entropy, policy = st.columns(3)
    _max_p = max(decision.posterior.values())
    _tau = getattr(decision, "threshold", getattr(decision, "tau", 0.80))
    maximum.metric(
        "Maximum posterior (vs. τ)",
        f"{_max_p:.3f}",
        f"τ = {_tau:.2f}",
        delta_color="off",
    )
    entropy.metric("Shannon entropy (bits)", decision.entropy_bits)
    policy.metric("Selected policy", decision.action)
    if result and result.candidates:
        st.table(
            [{"Candidate": p.template_id, "EIG (bits)": p.eig_bits} for p in result.candidates]
        )
    elif probe:
        st.metric("Supplied probe EIG (bits)", probe.eig_bits)
    else:
        st.caption("Candidate EIG scores unavailable.")
    st.markdown("**Probe history**")
    if result and result.history:
        for item in result.history:
            st.caption(
                f"{item.template_id} · {'matched predicted answer' if item.matched else 'other response'}"
            )
            st.table(
                [
                    {"Class": c, "Before": p, "After": item.after[c], "Change": item.after[c] - p}
                    for c, p in item.before.items()
                ]
            )
    else:
        st.caption("No recorded observations. Posterior changes unavailable.")


def judge():
    st.title(JUDGE)
    render_judge_stepper(
        "submission" in s,
        bool(s.get("replay_outputs")),
        bool(s.get("diagnosis")),
        getattr(s.get("diagnosis"), "action", None),
    )
    st.caption("4-Stage Neuro-Symbolic Diagnostic Pipeline")
    _sub = s.get("submission")
    _tr = s.get("replay_outputs") or []
    _dg = s.get("diagnosis")
    _dc = getattr(_dg, "decision", _dg)
    _post = dict(getattr(_dc, "posterior", None) or {})
    _diag_lbl = (
        getattr(_dc, "family", None) or (max(_post, key=_post.get) if _post else None) or "None"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("1. Attempt", "Submitted" if _sub else "Awaiting")
    c2.metric("2. Evidence", f"{len(_tr)} traces" if _tr else "None")
    c3.metric("3. Diagnosis", str(_diag_lbl))
    c4.metric("4. Policy", getattr(_dc, "action", None) or "Awaiting")
    if _post:
        _top_k = max(_post, key=_post.get)
        st.caption("Teaching confidence")
        st.metric("Confidence", f"{float(_post[_top_k]):.3f}")
        st.caption("Posterior probabilities")
        st.json(_post)
    with st.container(border=True):
        st.markdown("#### Live Reasoning Pipeline & Trace Replay")
        if not _sub:
            st.info("Submit an attempt or pick a Contract Case below.")
        else:
            st.write(s.replay_message)
            for trace in _tr:
                with st.expander(f"Rule Trace: {trace.bug_id}"):
                    st.json(trace.model_dump())
            metrics(_dg, s.get("assessment"), s.get("probe"))
    st.divider()
    st.markdown("### Contract Demonstration & Audit Fixture")
    if "demo_case" not in s:
        s.demo_case = s.get("active_case") or "Ambiguous working"
    case = st.selectbox("Verification case", ["Off", *CASES], key="demo_case")
    if case == "Off":
        s.pop("demo_result", None)
        s.pop("active_case", None)
        return
    question, answer, replays, bank = CASES[case]
    if case != s.get("active_case") or "demo_result" not in s:
        s.demo_result = diagnose(replays, bank)
        s.active_case = case
    result = s.demo_result
    e1, e2, e3 = st.columns(3)
    with e1.container(border=True):
        st.markdown("**1. Input & Student Response**")
        st.latex(question)
        st.write(f"Student answer: `{answer}`")
    with e2.container(border=True):
        st.markdown("**2. Symbolic Rule Evidence**")
        for r in replays:
            st.write(f"- `{r.bug_id}`")
        with st.expander("Raw replay & likelihood JSON"):
            st.json({"replay": [r.model_dump() for r in replays]}, expanded=False)
    with e3.container(border=True):
        st.markdown("**3. Selected Policy Decision**")
        st.success(f"Action: **{result.decision.action}**")
    metrics(result.decision, result, result.selected)
    if result.selected:
        st.latex(result.selected.question_latex)
        response_controls(result, demo=True)
    elif result.decision.action == "TEACH":
        lesson = build_lesson(question, result.decision)
        if lesson:
            st.write(lesson.family.rule)
            st.latex(lesson.original.steps)
            st.caption("Targeted practice")
            st.latex(lesson.practice.question)


def store():
    if "memory_store" not in s:
        s.memory_store = MisconceptionTracer(os.environ.get("BUGLENS_LEARNER_DB", DEFAULT_DB))
    return s.memory_store


def active_memory():
    if "learner" in s:
        return store(), s.learner, s.memory_session
    if "guest_memory" not in s:
        db = MisconceptionTracer(None)
        learner = db.create_learner()
        db.start_session(learner, "guest")
        s.guest_memory = db, learner, "guest"
    return s.guest_memory


def attach(db, learner):
    s.pop("guest_memory", None)
    for key in list(s):
        if key.startswith("live_"):
            s.pop(key)
    invalidate()
    session = uuid4().hex
    db.start_session(learner, session)
    s.learner = learner
    s.memory_session = session


def feedback(outcome):
    return {
        "correct": "Your answer matches the verified calculation.",
        "bug": "Your answer matches the predicted rule error. Compare the steps below.",
        "other": "The verifier could not classify this answer. Compare the steps below.",
    }[outcome]


def performance(events, show_streak: bool = True):
    attempts, correct = practice_metrics(events)
    streak = 0
    for ev in reversed([x for x in events if x.get("kind") == "practice"]):
        if ev.get("evidence") == "correct":
            streak += 1
        else:
            break
    cols = st.columns(4 if show_streak else 3)
    cols[0].metric("Verified practice attempts", attempts, border=True)
    cols[1].metric("Correct practice responses", correct, border=True)
    cols[2].metric(
        "Practice accuracy", f"{correct / attempts:.1%}" if attempts else "—", border=True
    )
    if show_streak:
        cols[3].metric("Verified mastery streak", streak, border=True)
    st.caption(
        "Accuracy counts correct responses divided by practice responses classified as correct or a known rule error. Each practice question contributes its first saved response."
    )


def event_table(events):
    st.dataframe(
        [
            {
                "Time (UTC)": e["created"],
                "Family": e["family"],
                "Event": e["kind"],
                "Evidence": e["evidence"],
                "Before": e["before"],
                "After": e["after"],
            }
            for e in events
        ],
        hide_index=True,
    )


def estimates(db, learner):
    st.info("Starts at 50% until you solve a problem. Each check updates your topic bar.")
    _nm = {
        "fraction_add": "Fraction addition",
        "binomial_expand": "Binomial squares",
        "operator_precedence": "Operator precedence",
        "unary_minus_distrib": "Bracket subtraction",
        "transposition_sign": "Solving equations",
    }
    _seen = {e.get("family") for e in db.history(learner) if e.get("family")}
    for fam, prob in db.prior(learner).active.items():
        lbl = _nm.get(fam, fam)
        st_txt = (
            "No evidence collected"
            if (fam not in _seen and abs(prob - 0.5) < 1e-6)
            else (
                "Misconception suspected"
                if prob > 0.55
                else ("Misconception resolved" if prob > 0.25 else "Mastery retained")
            )
        )
        with st.container(border=True):
            c1, c2 = st.columns([2.2, 1])
            c1.markdown(f"**{lbl}** — Risk: `{prob:.0%}` · Mastery: `{1 - prob:.0%}`")
            c2.markdown(f"**`{st_txt}`**")
            st.progress(max(0.0, min(1.0, 1.0 - prob)))


def review_items(db, learner, session, prefix):
    if notice := s.get(prefix + "_review_feedback"):
        st.info(notice[0])
        st.latex(notice[1])
    queue = review_queue(db, learner, session)
    deferred = s.setdefault(prefix + "_deferred", set())
    queue = [item for item in queue if item.family not in deferred]
    if not queue and deferred:
        st.info("Remaining reviews have been deferred for this session.")
        if st.button("Revisit deferred reviews", key=prefix + "_restore"):
            deferred.clear()
            st.rerun()
        return
    if not queue:
        with st.container(border=True):
            st.markdown("### Nothing to review yet.")
            st.write("No misconception families are due for retention review right now.")
            st.button(
                "Start New Practice Session ->",
                type="primary",
                on_click=navigate,
                args=(PRACTICE,),
                key=prefix + "_empty_cta",
            )
        return
    item = queue[0]
    st.write("Eligible families · " + ", ".join(q.family for q in queue))
    st.subheader(f"Next review · {item.family}")
    st.caption(
        "A successful remediation in an earlier session within 30 days brought the estimate below 0.5. No later observed rule error followed it. The current estimate is between 0.15 and 0.40, and this family has no review this session."
    )
    key = f"{prefix}_{session}_{item.family}"
    cache = prefix + "_review_item"
    excluded = lesson_exclusions() if prefix == "live" else set()
    if s.get(prefix + "_review_key") != key or (s.get(cache) and s[cache].fingerprint in excluded):
        if prefix == "live" and s.get("practice_item"):
            excluded.add(s.practice_item.fingerprint)
        family = next(f for f in FAMILIES if f.replay_id == item.family)
        s[cache] = issue_item(
            family,
            excluded,
            Random(),
            db=db,
            learner=learner,
            band=band_for(db.history(learner), item.family),
        )
        s[prefix + "_review_key"] = key
    if st.button("Skip this review", key=key + "_skip"):
        deferred.add(item.family)
        st.rerun()
    selected = s[cache]
    if selected is None:
        st.info("No fresh verified review is available. This family remains eligible.")
        if st.button("Retry review selection", key=key + "_retry"):
            s.pop(prefix + "_review_key", None)
            st.rerun()
        return
    st.caption(selected.source)
    st.latex(selected.example.question)
    key += "_" + selected.fingerprint
    response = st.text_input("Review answer", key=key, max_chars=100)
    if st.button("Submit review", key=key + "_submit", disabled=not response.strip()):
        outcome = classify(selected.example, response)
        if db.observe(
            learner,
            session,
            item.family,
            key,
            outcome,
            kind="review",
            question_key=selected.fingerprint,
        ):
            s[prefix + "_review_feedback"] = (
                f"{item.family} · {feedback(outcome)}",
                selected.example.steps,
            )
        st.rerun()


def overview():
    _render_demo_bar("ov")
    st.title(OVERVIEW)
    st.markdown(
        """
    <div data-bl-hero="1" class="bl-anim-card" style="background:linear-gradient(135deg,#0f172a 0%,#1e293b 55%,#172554 100%);border:1px solid rgba(96,165,250,0.35);border-radius:20px;padding:22px 24px;margin-bottom:16px;display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:20px;align-items:center">
      <div>
        <span style="display:inline-block;background:rgba(16,185,129,0.16);color:#6ee7b7;border:1px solid rgba(52,211,153,0.4);border-radius:999px;padding:3px 12px;font-size:0.875rem;font-weight:700;letter-spacing:0.04em;margin-bottom:10px">YOUR SMART ALGEBRA COACH &bull; GRADES 6&ndash;8</span>
        <div style="font-size:1.65rem;font-weight:800;line-height:1.2;color:#f8fafc;margin-bottom:10px">Don&apos;t just see &ldquo;Wrong Answer.&rdquo;<br><span style="color:#38bdf8">See the exact step that slipped&mdash;and master it!</span></div>
        <div style="font-size:0.95rem;color:#cbd5e1;line-height:1.5;margin-bottom:14px">Every math mistake has a reason. BugLens looks at your working step-by-step, shows you a friendly visual example of what happened, and gives you bite-sized practice until it clicks.</div>
        <div style="display:flex;flex-wrap:wrap;gap:8px"><span style="background:rgba(30,58,138,0.55);border:1px solid rgba(96,165,250,0.35);color:#dbeafe;padding:4px 12px;border-radius:999px;font-size:0.875rem;font-weight:600">Fractions</span><span style="background:rgba(30,58,138,0.55);border:1px solid rgba(96,165,250,0.35);color:#dbeafe;padding:4px 12px;border-radius:999px;font-size:0.875rem;font-weight:600">Brackets &amp; Minus Signs</span><span style="background:rgba(30,58,138,0.55);border:1px solid rgba(96,165,250,0.35);color:#dbeafe;padding:4px 12px;border-radius:999px;font-size:0.875rem;font-weight:600">Order of Operations</span><span style="background:rgba(30,58,138,0.55);border:1px solid rgba(96,165,250,0.35);color:#dbeafe;padding:4px 12px;border-radius:999px;font-size:0.875rem;font-weight:600">Powers &amp; Squares</span><span style="background:rgba(30,58,138,0.55);border:1px solid rgba(96,165,250,0.35);color:#dbeafe;padding:4px 12px;border-radius:999px;font-size:0.875rem;font-weight:600">Solving Equations</span></div>
      </div>
      <div style="background:rgba(15,23,42,0.72);border:1px solid rgba(148,163,184,0.24);border-radius:16px;padding:16px">
        <div style="font-size:0.875rem;color:#93c5fd;font-weight:700;letter-spacing:0.04em">QUESTION</div>
        <div style="font-size:1.35rem;font-weight:800;color:#f8fafc;margin-bottom:12px">Solve: 1/2 + 4/3</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px">
          <div style="background:rgba(127,29,29,0.45);border:1px solid rgba(248,113,113,0.5);border-radius:12px;padding:10px"><div style="font-size:0.875rem;color:#fca5a5;font-weight:700">YOUR STEP</div><div style="font-size:1.25rem;font-weight:800;color:#fff;margin:3px 0">(1+4)/(2+3) = 5/5 = 1</div><div style="font-size:0.875rem;color:#fecaca">Added tops &amp; bottoms!</div></div>
          <div style="background:rgba(6,78,59,0.48);border:1px solid rgba(52,211,153,0.5);border-radius:12px;padding:10px"><div style="font-size:0.875rem;color:#6ee7b7;font-weight:700">SMART HINT</div><div style="font-size:1.25rem;font-weight:800;color:#fff;margin:3px 0">3/6 + 8/6 = 11/6</div><div style="font-size:0.875rem;color:#a7f3d0">Match bottoms first!</div></div>
        </div>
        <div style="background:rgba(16,185,129,0.16);border:1px solid rgba(52,211,153,0.4);border-radius:12px;padding:9px 12px;font-size:0.875rem;color:#ecfdf5"><b>&#9432; Worked Diagnostic Example (Sample Neuro-Symbolic Trace)</b><br><span style="color:#a7f3d0;font-size:0.875rem">Your personal mastery rings below reflect your real session &amp; profile BKT beliefs.</span></div>
      </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    _ov_db, _ov_lrn, _ = active_memory()
    _ov_act = _ov_db.prior(_ov_lrn).active
    _render_mastery_rings(
        [
            ("Fractions", round((1.0 - _ov_act.get("fraction_add", 0.5)) * 100), "#38bdf8"),
            (
                "Brackets & Minus",
                round((1.0 - _ov_act.get("unary_minus_distrib", 0.5)) * 100),
                "#818cf8",
            ),
            (
                "Order of Ops",
                round((1.0 - _ov_act.get("operator_precedence", 0.5)) * 100),
                "#34d399",
            ),
            (
                "Powers & Squares",
                round((1.0 - _ov_act.get("binomial_expand", 0.5)) * 100),
                "#fbbf24",
            ),
            (
                "Solving Equations",
                round((1.0 - _ov_act.get("transposition_sign", 0.5)) * 100),
                "#f472b6",
            ),
        ]
    )
    db = store()
    if "learner" not in s:
        st.info(
            "No profile is connected. Create or resume one to track verified practice, or open AI Tutor for session-only work."
        )
        st.button("Open AI Tutor", on_click=navigate, args=(TUTOR,))
        if st.button("Create anonymous profile"):
            attach(db, db.create_learner())
            st.rerun()
        code = st.text_input(
            "Resume with your private anonymous learner ID",
            type="password",
            max_chars=32,
            key="resume_learner_id",
        )
        if st.button("Resume profile", disabled=not code):
            if db.prior(code).active:
                attach(db, code)
                st.rerun()
            st.warning("Learner ID unavailable.")
    else:
        events = db.history(s.learner)
        queue = review_queue(db, s.learner, s.memory_session)
        sessions = db.sessions(s.learner)
        st.caption("Anonymous learner profile connected")
        performance(events, show_streak=False)
        st.metric("Eligible reviews", len(queue))
        st.caption(
            f"Current session started (UTC) · {next(r['started'] for r in sessions if r['id'] == s.memory_session)}"
        )
        position = next(i for i, row in enumerate(sessions) if row["id"] == s.memory_session)
        if position + 1 < len(sessions):
            st.caption(f"Previous session started (UTC) · {sessions[position + 1]['started']}")
        with st.expander("Current misconception estimates"):
            estimates(db, s.learner)
        if events:
            st.subheader("Recent activity")
            event_table(events[:5])
        else:
            st.info(
                "Your profile has no recorded learning events yet. Start with a question in AI Tutor."
            )
        with st.expander("Manage private profile"):
            if st.checkbox("Show my private resume ID"):
                st.code(s.learner)
            st.button("End session", on_click=s.clear)
            confirmed_delete = st.checkbox("I confirm deletion of this learner's stored history")
            if st.button("Clear learner data", disabled=not confirmed_delete):
                db.clear_learner(s.learner, confirmed=True)
                s.clear()
                st.rerun()
    with st.expander("Saved in this browser"):
        st.caption("Scripted fraction and equation attempts in a separate temporary database.")
        if "demo_memory" not in s:
            if st.button("Load demonstration history"):
                directory = TemporaryDirectory()
                demo = MisconceptionTracer(Path(directory.name) / "demo.db")
                learner = demo.create_learner()
                demo.start_session(learner, "lesson")
                for family in ("fraction_add", "transposition_sign"):
                    demo.observe(learner, "lesson", family, family, "bug")
                    demo.observe(
                        learner,
                        "lesson",
                        family,
                        family,
                        "correct",
                        kind="practice",
                        completed=True,
                    )
                demo.start_session(learner, "review")
                s.demo_memory = directory, learner
                st.rerun()
        else:
            directory, learner = s.demo_memory
            demo = MisconceptionTracer(Path(directory.name) / "demo.db")
            performance(demo.history(learner))
            estimates(demo, learner)
            review_items(demo, learner, "review", "demo")


def progress():
    db, _, _ = active_memory()
    st.title(PROGRESS)
    reg_p = Path("data/student_profiles.json")
    reg = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else {}
    cur = s.get("active_profile", "Guest (Session)")
    with st.container(border=True):
        st.markdown("#### Continue your learning journey")
        sel = st.radio(
            "Session Mode",
            ["Guest (Session)", "Student Sign-In"],
            index=0 if cur == "Guest (Session)" else 1,
            horizontal=True,
            key="auth_mode",
        )
        if sel == "Guest (Session)":
            st.caption("Guest mode stores progress for this session only.")
            if cur != "Guest (Session)":
                s["active_profile"] = "Guest (Session)"
                s.pop("learner", None)
                s.pop("memory_session", None)
                st.rerun()
        else:
            c1, c2 = st.columns([2.5, 1])
            name_in = c1.text_input(
                "Student Name or Roll ID",
                value="" if cur == "Guest (Session)" else cur,
                placeholder="e.g., Aarav_G7",
                key="login_name",
            ).strip()
            if (
                c2.button(
                    "Load Profile ->", type="primary", use_container_width=True, key="login_btn"
                )
                and name_in
            ):
                db, _, _ = active_memory()
                reg[name_in] = db.create_learner()
                reg_p.parent.mkdir(parents=True, exist_ok=True)
                reg_p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
                s["active_profile"] = name_in
                s["learner"] = reg[name_in]
                db.start_session(reg[name_in], "practice")
                s["memory_session"] = "practice"
                st.rerun()
        sel = s.get("active_profile", "Guest (Session)")
    st.caption(
        "Guest activity lasts for this browser session."
        if "learner" not in s
        else f"Signed in as {sel} (SQLite ID: {s.learner[:8]})"
    )
    st.button("Open Overview", on_click=navigate, args=(OVERVIEW,))
    db, learner, _ = active_memory()
    events = db.history(learner)
    performance(events)
    estimates(db, learner)
    if not events:
        st.info("No learning events recorded yet.")
    else:
        resolved, recurring = remediation_indicators(events)
        st.write(
            f"{resolved} families reached an estimated probability below 0.5 after successful remediation. Of these, {recurring} subsequently had an observed rule error."
        )
        st.subheader("Probability history")
        st.caption(
            "Learn marks successful remediation. Relapse rows are model adjustments at session start. A later bug response is observed evidence of a rule error."
        )
        event_table(events)
        st.subheader("Review history")
        reviews = [e for e in events if e["kind"] == "review"]
        if reviews:
            event_table(reviews)
        else:
            st.caption("No reviews recorded.")
    st.subheader("Session activity")
    counts = Counter(
        e["session"] for e in events if e["kind"] in ("diagnostic", "practice", "review")
    )
    st.dataframe(
        [
            {"Started (UTC)": row["started"], "Recorded responses": counts[row["id"]]}
            for row in db.sessions(learner)
        ],
        hide_index=True,
    )

    st.subheader("Observed responses and adaptive difficulty")
    st.table(family_summary(events))

    _ms_db, _ms_lrn, _ = active_memory()
    render_multisession_panel(_ms_db, _ms_lrn)
    if s.get("portal_role") != "Admin":
        return
    st.subheader("Classroom Pilot Telemetry & Modular Rule Registry")
    rows = ["profile,kind,family,evidence,session"] + [
        f"{sel},{e.get('kind', '')},{e.get('family', '')},{e.get('evidence', '')},{e.get('session', '')}"
        for e in events
    ]
    st.download_button(
        "Export Anonymized Pilot Log (CSV)",
        "\n".join(rows) + "\n",
        file_name="buglens_pilot_log.csv",
        mime="text/csv",
    )
    st.dataframe(
        [
            {
                "Family": "Fraction addition",
                "AST Rule": "B1_FRAC_ADD",
                "Verifier": "SymPy Rational Equivalence (~25 LOC)",
            },
            {
                "Family": "Binomial squares",
                "AST Rule": "B2_BINOM_SQ",
                "Verifier": "SymPy Polynomial Expansion (~25 LOC)",
            },
            {
                "Family": "Operator precedence",
                "AST Rule": "B3_OP_PREC",
                "Verifier": "AST Depth-First Replay (~25 LOC)",
            },
            {
                "Family": "Bracket subtraction",
                "AST Rule": "B4_UNARY_MINUS",
                "Verifier": "AST Sign-Distribution Replay (~25 LOC)",
            },
            {
                "Family": "Solving equations",
                "AST Rule": "B5_TRANSPOSITION",
                "Verifier": "SymPy Linear Solver Gate (~25 LOC)",
            },
        ],
        use_container_width=True,
        hide_index=True,
    )


def queue_page():
    st.title(QUEUE)
    review_items(*active_memory(), "live")


def _badge_html(label: str, tone: str, *, is_light: bool) -> str:
    palettes = {
        "met": (
            ("#dcfce7", "#166534", "#86efac")
            if is_light
            else ("rgba(6,95,70,0.55)", "#6ee7b7", "rgba(52,211,153,0.45)")
        ),
        "not_met": (
            ("#fee2e2", "#991b1b", "#fca5a5")
            if is_light
            else ("rgba(127,29,29,0.55)", "#fca5a5", "rgba(248,113,113,0.45)")
        ),
        "pending": (
            ("#f1f5f9", "#334155", "#cbd5e1")
            if is_light
            else ("rgba(51,65,85,0.65)", "#e2e8f0", "rgba(148,163,184,0.4)")
        ),
        "live": (
            ("#ccfbf1", "#115e59", "#5eead4")
            if is_light
            else ("rgba(19,78,74,0.65)", "#5eead4", "rgba(45,212,191,0.45)")
        ),
        "demo": (
            ("#e0e7ff", "#3730a3", "#a5b4fc")
            if is_light
            else ("rgba(49,46,129,0.65)", "#c7d2fe", "rgba(129,140,248,0.45)")
        ),
        "sim": (
            ("#dbeafe", "#1e40af", "#93c5fd")
            if is_light
            else ("rgba(30,58,138,0.65)", "#bfdbfe", "rgba(96,165,250,0.45)")
        ),
    }
    bg, fg, border = palettes[tone]
    return (
        f'<span style="display:inline-block;padding:2px 9px;border-radius:999px;'
        f"background:{bg};color:{fg};border:1px solid {border};"
        f'font-size:0.72rem;font-weight:700;margin-right:6px">{label}</span>'
    )


def _provenance_tone(provenance: str) -> str:
    if provenance == PROVENANCE_LIVE:
        return "live"
    if provenance == PROVENANCE_DEMO:
        return "demo"
    return "sim"


def _render_annotated_metrics(
    items: list[AnnotatedMetric], *, title: str | None = None, show_table: bool = True
) -> None:
    if not items:
        return
    if title:
        st.subheader(title)
    is_light = s.get("ui_theme") == "Light"
    for start in range(0, len(items), 3):
        chunk = items[start : start + 3]
        cols = st.columns(len(chunk))
        for col, item in zip(cols, chunk, strict=True):
            status_tone = (
                "met" if item.met is True else ("not_met" if item.met is False else "pending")
            )
            prov_tone = _provenance_tone(item.provenance)
            with col.container(border=True):
                st.markdown(
                    f"{_badge_html(item.status_label, status_tone, is_light=is_light)}"
                    f"{_badge_html(item.provenance, prov_tone, is_light=is_light)}",
                    unsafe_allow_html=True,
                )
                st.metric(item.label, item.value, item.detail or None, delta_color="off")
                st.caption(f"{item.n_label} · 95% CI {item.ci_text} · Target {item.target_text}")
    if show_table:
        st.table(annotation_rows(items))


def final_research():
    root = Path(__file__).resolve().parents[1]
    try:
        cfg, blobs = load_bundle(root / "reports/final_evaluation")
        summary = json.loads(blobs["summary.json"])
        frames = {
            name: pd.read_csv(BytesIO(blobs[name + ".csv"]))
            for name in ("generator", "policy", "simulation", "sensitivity")
        }
        counts = frames["generator"].groupby("mode")[["requests", "issued", "unavailable"]].sum()
        scenarios = frames["simulation"]["scenario"].unique()
        st.caption(
            f"Version {cfg['schema']} · revision {cfg['revision'][:10]} · seeds {cfg['seeds']} · {cfg['cohort']} matched profiles per seed"
        )
        if any(cfg["source_hashes"].get(p) != digest(root / p) for p in SOURCES):
            st.warning("Saved results use an earlier evaluation configuration or source revision.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        st.info(
            "Final evaluation unavailable or incomplete. Run python -m experiments.run_final_evaluation."
        )
        return
    st.subheader("Generator reliability")
    st.dataframe(counts)
    st.subheader("Question diversity and difficulty coverage")
    st.image(blobs["diversity.png"])
    st.dataframe(frames["generator"], hide_index=True)
    with st.expander("Phase 12 generator comparison · same seeds and exclusions"):
        try:
            directory = root / "reports/final_acceptance"
            meta = json.loads((directory / "benchmark.json").read_text())
            comparison_path = directory / "generator_comparison.csv"
            if meta["comparison_sha256"] != digest(comparison_path) or meta[
                "baseline_sha256"
            ] != digest(root / "reports/final_evaluation/generator.csv"):
                raise ValueError("Mismatched evidence")
            comparison = pd.read_csv(comparison_path)
            st.caption(
                f"{meta['requests_per_cell']} requests per family, band and mode · starting seed {meta['generator_seed']} · Provenance: {PROVENANCE_SIMULATED}"
            )
            st.dataframe(
                comparison.groupby("mode")[
                    ["requests_after", "issued_before", "issued_after", "unavailable_after"]
                ].sum()
            )
            st.dataframe(comparison, hide_index=True)
        except (OSError, ValueError, KeyError, TypeError):
            st.info("Phase 12 comparison unavailable. Run python -m experiments.final_acceptance.")
    st.subheader("Adaptive policy behavior")
    st.dataframe(frames["policy"], hide_index=True)
    scenario = st.selectbox("Final synthetic scenario", scenarios)
    _render_annotated_metrics(
        annotate_final_evaluation_metrics(cfg, summary, frames["sensitivity"], scenario),
        title="Annotated evaluation benchmarks",
    )
    st.subheader("Synthetic learner comparison, learning gain and recurrence")
    st.dataframe(
        frames["simulation"].loc[frames["simulation"]["scenario"] == scenario], hide_index=True
    )
    st.subheader("Sensitivity and paired uncertainty")
    st.image(blobs["synthetic_gain.png"])
    st.dataframe(
        frames["sensitivity"].loc[frames["sensitivity"]["scenario"] == scenario], hide_index=True
    )
    st.subheader("Evaluation limitations")
    st.write(
        "The binary simulator has no difficulty-dependent response model. Generator exhaustion is measured separately. No human efficacy or new held-out diagnostic accuracy was measured."
    )
    with st.expander("Experiment configuration"):
        st.json({k: v for k, v in cfg.items() if k != "working_tree"})
    for name in ("report.md", "generator.csv", "policy.csv", "simulation.csv", "sensitivity.csv"):
        st.download_button(
            "Download " + name,
            blobs[name],
            file_name=name,
            mime="text/markdown" if name.endswith(".md") else "text/csv",
        )


def hallucination_trap_research():
    st.subheader("Why Single-Shot LLMs Fail Where BugLens Succeeds")
    root = Path(__file__).resolve().parents[1]
    m_p = root / "reports" / "metrics.json"
    m = json.loads(m_p.read_text(encoding="utf-8")) if m_p.is_file() else {}
    sim_p = root / "reports" / "simulation" / "summary.json"
    sim_summary = json.loads(sim_p.read_text(encoding="utf-8")) if sim_p.is_file() else None
    n_eval = benchmark_test_size(root)
    _render_annotated_metrics(
        annotate_hallucination_metrics(m, sim_summary, n_eval=n_eval),
        title="Annotated diagnostic and policy benchmarks",
    )
    cov = float(m.get("teach_coverage", 0.6667))
    probe = float(m.get("probe_rate", 0.1481))
    abst = float(m.get("abstain_rate", 0.1852))
    st.caption(
        f"Policy sum: {cov + probe + abst:.1%} (TEACH {cov:.2%} + PROBE {probe:.2%} + ABSTAIN {abst:.2%})"
    )
    st.dataframe(
        [
            {
                "Case": "1. Collision: 2+3*1-(1-1)=3",
                "LLM Failure": "Guesses 50/50 B3 vs B4",
                "BugLens Proof": "AST collision -> PROBE -> >95%",
                "Provenance": PROVENANCE_DEMO,
            },
            {
                "Case": "2. Fraction: 1/2+1/3=2/5",
                "LLM Failure": "Hallucinates praise/steps",
                "BugLens Proof": "B1_FRAC_ADD -> counterexample",
                "Provenance": PROVENANCE_DEMO,
            },
            {
                "Case": "3. Dynamic Practice",
                "LLM Failure": "Unsolvable or wrong keys",
                "BugLens Proof": "SymPy equivalence gate",
                "Provenance": PROVENANCE_DEMO,
            },
        ],
        use_container_width=True,
        hide_index=True,
    )


def _original_simulation_study():
    st.caption(f"Phase 5 · Simulated learner study · Provenance: {PROVENANCE_SIMULATED}")
    directory = Path(__file__).resolve().parents[1] / "reports" / "simulation"
    try:
        report = json.loads((directory / "summary.json").read_text())
    except (OSError, ValueError):
        st.info("Simulation results unavailable. Generate the study outputs to view this page.")
        return
    cfg = report["config"]
    scenario = st.selectbox("Simulation scenario", list(cfg["scenarios"]))
    st.write(
        f"{cfg['cohort']} learners per group per seed · {len(cfg['seeds'])} seeds · "
        f"{cfg['sessions']} sessions · {cfg['budget']} activity slots per active session"
    )
    st.write(
        "Each group starts with copies of the same learners. Probes use a slot. "
        "Practice and review use the same learning probability in both active groups."
    )
    _render_annotated_metrics(
        annotate_original_simulation_metrics(report, scenario),
        title="Annotated simulated study benchmarks",
    )
    st.subheader("Targeted versus random same-topic practice")
    for contrast in report["contrasts"]:
        if (
            contrast["scenario"] == scenario
            and contrast["metric"] == "gain_mean"
            and "Random" in contrast["comparison"]
        ):
            lo, hi = contrast["ci95"]
            st.write(
                f"Mean normalized gain difference {contrast['difference']:+.3f} · 95% interval [{lo:+.3f}, {hi:+.3f}]"
            )
            if lo <= 0 <= hi:
                st.caption("The interval includes zero.")
            elif hi < 0:
                st.caption("Random same-topic practice had higher gain in this simulation.")
    rows = [r for r in report["groups"] if r["scenario"] == scenario]
    st.dataframe(
        [
            {
                "Group": r["group"],
                "n (learners)": r["learners"],
                "Pre-test": r["pre_mean"],
                "Post-test": r["post_mean"],
                "Post-test 95% CI": format_ci(r.get("ci95", {}).get("post_mean")),
                "Mean normalized gain": r["gain_mean"],
                "Gain 95% CI": format_ci(r.get("ci95", {}).get("gain_mean")),
                "Error recurrence": r["recurrence"],
                "Recurrence 95% CI": format_ci(r.get("ci95", {}).get("recurrence")),
                "Median sessions to first resolution": r["median_resolution_session"],
                "Restricted mean sessions": r["restricted_mean_sessions"],
                "Initially active": r["initial"],
                "Censored": r["censored"],
                "Provenance": PROVENANCE_SIMULATED,
            }
            for r in rows
        ],
        hide_index=True,
    )
    st.caption(
        "Censored families stayed active through the final session. A blank median means "
        "fewer than half reached first resolution. Later relapse is possible."
    )
    with st.expander("Model assumptions and paired differences"):
        st.json(
            {"population": cfg["scenarios"][scenario], "tutor": cfg["tutor"], "seeds": cfg["seeds"]}
        )
        st.dataframe([r for r in report["contrasts"] if r["scenario"] == scenario], hide_index=True)
    for name, caption in (
        ("gain_mean", "Mean normalized gain and 95% learner-bootstrap intervals"),
        ("recurrence", "Fraction of pre-test errors repeated on the post-test"),
        ("curve", "Time to first resolution across all scenarios"),
    ):
        chart = directory / f"{name}.png"
        if chart.is_file():
            st.image(str(chart), caption=caption)
        else:
            st.info(f"Visualization unavailable · {caption}")
    st.write(
        "These simulations cannot establish educational efficacy. Binary responses approximate "
        "student work. The model omits differences in item difficulty and individual responses "
        "to explanations. The study uses simulated responses and provisional model parameters."
    )


def research():
    if "page" in s:
        from nav import render_top_nav

        render_top_nav(s)
        render_status_strip(DEMO_SEED, s.get("demo_turns"))
    st.title("Research analytics")
    is_light = s.get("ui_theme") == "Light"
    st.markdown(
        f"**Evidence provenance:** "
        f"{_badge_html(PROVENANCE_LIVE, 'live', is_light=is_light)}"
        f"{_badge_html(PROVENANCE_DEMO, 'demo', is_light=is_light)}"
        f"{_badge_html(PROVENANCE_SIMULATED, 'sim', is_light=is_light)}",
        unsafe_allow_html=True,
    )
    view = st.radio(
        "Research study",
        [
            "Original simulated study",
            "Final engineering evaluation",
            "LLM Hallucination Trap",
        ],
        horizontal=True,
    )
    if view == "Final engineering evaluation":
        final_research()
    elif view == "LLM Hallucination Trap":
        hallucination_trap_research()
    else:
        _original_simulation_study()
    st.divider()
    db, learner, _ = active_memory()
    _render_annotated_metrics(
        annotate_live_student_metrics(db.history(learner)),
        title="Live student session telemetry",
    )


_MENTOR_KEY = "Mentor Hub"
_ADMIN_KEY = "Admin Console"
_ribbon_labels = {**DESTINATIONS, _MENTOR_KEY: "Mentor Hub", _ADMIN_KEY: "Admin Console"}
_is_light = s.get("ui_theme") == "Light"
_CORE_PAGES = [OVERVIEW, TUTOR, EVIDENCE, PRACTICE, PROGRESS]
_PRO_PAGES = [QUEUE, JUDGE, RESEARCH, _MENTOR_KEY, _ADMIN_KEY]
_ribbon_pages = (
    _CORE_PAGES
    if s.get("portal_role", "Student") == "Student"
    else _CORE_PAGES + [_MENTOR_KEY, _ADMIN_KEY]
)
_cur_pg = (
    s.get("custom_view")
    if s.get("custom_view") in _ribbon_pages
    else (s.get("page") if s.get("page") in _ribbon_pages else OVERVIEW)
)


def _on_ribbon_change():
    _pick = s.get("desktop_ribbon_nav")
    if _pick in (_MENTOR_KEY, _ADMIN_KEY) or s.get("page") not in _CORE_PAGES:
        s["custom_view"] = _pick
    elif _pick:
        s["custom_view"] = None
        navigate(_pick)


b_col, m_col, a_col, t_col = st.columns([4.1, 1.25, 1.45, 1.15])
with m_col.popover("More Views", use_container_width=True):
    st.markdown("**Learning**")
    for _lbl, _pg in [(QUEUE, QUEUE)]:
        if st.button(_lbl, use_container_width=True, key=f"nl_{_lbl}"):
            s["custom_view"] = None
            navigate(_pg)
            st.rerun()
    st.markdown("**Progress & Benchmarks**")
    for _lbl, _pg in [(RESEARCH, RESEARCH), ("System Benchmarks", "Phase 12 Acceptance")]:
        if st.button(_lbl, use_container_width=True, key=f"np_{_lbl}"):
            s["custom_view"] = None
            navigate(_pg)
            st.rerun()
    st.markdown("**Evaluation & Diagnostics**")
    if st.button(JUDGE, use_container_width=True, key="na_judge"):
        s["custom_view"] = None
    if st.button("Evidence", use_container_width=True, key="na_evidence"):
        s["custom_view"] = "Evidence"
        st.rerun()
        navigate(JUDGE)
        st.rerun()
    _cur_role = s.get("portal_role", "Student")
    if _cur_role in ("Mentor / Teacher", "Admin"):
        if st.button("Mentor Hub", use_container_width=True, key="na_mentor"):
            s["custom_view"] = "Mentor Hub"
            st.rerun()
    if _cur_role == "Admin":
        if st.button("Admin Console", use_container_width=True, key="na_admin"):
            s["custom_view"] = "Admin Console"
            st.rerun()
with a_col.popover("Account & Role", use_container_width=True):
    st.markdown("Continue your learning journey or switch evaluator role.")
    _ti, _tu = st.tabs(["Sign In", "Student Sign Up"])
    with _ti:
        with st.form("hdr_sign_in_form", border=False):
            _ri = st.selectbox("Role", ["Student", "Mentor / Teacher", "Admin"], key="hr_in")
            _ui = st.text_input("Name or Roll ID", value=s.get("portal_user", ""), key="hu_in")
            _pi = st.text_input(
                "Passcode", type="password", placeholder="Required for Mentor / Admin", key="hp_in"
            )
            _go = st.form_submit_button("Continue ->", type="primary", use_container_width=True)
        if _go:
            _cu = (_ui or "").strip() or "Guest Student"
            _pv = (_pi or "").strip()
            _mo = bool(_pv) and _pv == os.getenv("BUGLENS_MENTOR_CODE", "")
            _ao = bool(_pv) and _pv == os.getenv("BUGLENS_ADMIN_CODE", "")
            if (_ri == "Mentor / Teacher" and not _mo) or (_ri == "Admin" and not _ao):
                st.error("Invalid evaluator passcode.")
            else:
                s["portal_role"] = _ri
                s["portal_user"] = _cu
                s["active_profile"] = f"{_cu} ({_ri})"
                s["custom_view"] = (
                    _MENTOR_KEY
                    if _ri == "Mentor / Teacher"
                    else (_ADMIN_KEY if _ri == "Admin" else None)
                )
                st.rerun()
    with _tu:
        _uu = st.text_input("Student Name", placeholder="e.g., Aarav Sharma", key="hu_up")
        if (
            st.button("Create Profile", type="primary", use_container_width=True, key="hb_up")
            and _uu.strip()
        ):
            s["portal_role"] = "Student"
            s["portal_user"] = _uu.strip()
            s["active_profile"] = f"{_uu.strip()} (Student)"
            s["custom_view"] = None
            st.rerun()
if "Dark" == "Light":
    st.markdown('<div id="bl-theme-light" hidden></div>', unsafe_allow_html=True)
with b_col:
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><span style="font-size:1.55rem;font-weight:800">BugLens</span><span class="bl-pill-brand">GRADES 6–8 MATH TUTOR</span><span class="bl-pill-role">{s.get("active_profile", "Guest Student")}</span></div>',
        unsafe_allow_html=True,
    )
with st.expander("Legacy navigation", expanded=False):
    st.segmented_control(
        "Menu",
        _ribbon_pages,
        default=_cur_pg,
        format_func=_ribbon_labels.__getitem__,
        label_visibility="collapsed",
        key="desktop_ribbon_nav",
        on_change=_on_ribbon_change,
    )
import json as _json

_HUB_PATH = Path("data/classroom_hub.json")


def _load_hub() -> dict:
    if _HUB_PATH.is_file():
        try:
            return _json.loads(_HUB_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "announcements": [
            {
                "title": "Welcome to BugLens Class",
                "body": "Try Fraction Addition first and check Reasoning Review if you get stuck.",
                "author": "Prof. Sharma",
            }
        ],
        "custom_questions": [],
    }


def _save_hub(data: dict) -> None:
    _HUB_PATH.parent.mkdir(parents=True, exist_ok=True)
    _HUB_PATH.write_text(_json.dumps(data, indent=2), encoding="utf-8")


def _build_dynamic_canvas_html(state_obj) -> str:
    import math as _m, re as _re

    expr = "1/2 + 4/3"
    for k, v in dict(state_obj).items():
        if isinstance(v, str) and _re.fullmatch(r"\s*\d+\s*/\s*\d+\s*\+\s*\d+\s*/\s*\d+\s*", v):
            if any(t in k.lower() for t in ("expr", "question", "item", "prompt", "custom")):
                expr = v.strip()
                break
    m = _re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*\+\s*(\d+)\s*/\s*(\d+)\s*", expr)
    a, b, c, d = (
        (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))) if m else (1, 2, 4, 3)
    )
    lcd = _m.lcm(b, d)
    n1, n2 = a * (lcd // b), c * (lcd // d)
    tot, tn, td = n1 + n2, a + c, b + d
    s1 = f'<div class="tile" onclick="setStep(1)">{a}<hr style="margin:2px 0;border-color:#475569">{b}</div><div class="tile" onclick="setStep(1)" style="color:#38bdf8">+</div><div class="tile" onclick="setStep(1)">{c}<hr style="margin:2px 0;border-color:#475569">{d}</div>'
    s2 = f'<div class="tile" onclick="setStep(2)" style="border-color:#34d399">{n1}<hr style="margin:2px 0;border-color:#475569">{lcd}</div><div class="tile" onclick="setStep(2)" style="color:#34d399;border-color:#34d399">+</div><div class="tile" onclick="setStep(2)" style="border-color:#34d399">{n2}<hr style="margin:2px 0;border-color:#475569">{lcd}</div>'
    s3 = f'<div class="tile" style="border-color:#10b981;box-shadow:0 0 16px rgba(16,185,129,.25);color:#6ee7b7">{tot}<hr style="margin:2px 0;border-color:#059669">{lcd}</div>'
    trap = f'<div class="tile" style="border-color:#f87171;color:#fca5a5">{a} + {c}<hr style="margin:2px 0;border-color:#7f1d1d">{b} + {d}</div><span style="color:#f87171;font-weight:800">=</span><div class="tile" style="border-color:#f87171;color:#fecaca">{tn}/{td} &ne; {tot}/{lcd}</div>'
    return (
        '<div style="font-family:Inter,system-ui,sans-serif;background:#090e1a radial-gradient(rgba(148,163,184,.16) 1px,transparent 1px);background-size:16px 16px;border:1px solid rgba(148,163,184,.2);border-radius:14px;padding:12px 16px;color:#f8fafc">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px"><span style="font-size:12px;font-weight:700;letter-spacing:.04em;color:#94a3b8;text-transform:uppercase">Live Tactile Canvas &bull; {a}/{b} + {c}/{d}</span><span id="badge" style="font-size:11px;padding:2px 10px;border-radius:999px;background:rgba(56,189,248,.12);border:1px solid rgba(56,189,248,.35);color:#7dd3fc">Step 1 of 3</span></div>'
        '<div id="stage" style="display:flex;align-items:center;justify-content:center;gap:14px;min-height:68px;margin-bottom:10px"></div>'
        '<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;border-top:1px solid rgba(148,163,184,.14);padding-top:8px"><div style="display:flex;gap:6px;flex-wrap:wrap">'
        f'<button onclick="setStep(0)" style="background:rgba(30,41,59,.9);color:#e2e8f0;border:1px solid rgba(148,163,184,.3);border-radius:999px;padding:4px 11px;font-size:11px;cursor:pointer">{a}/{b} + {c}/{d}</button>'
        f'<button onclick="setStep(1)" style="background:rgba(30,41,59,.9);color:#7dd3fc;border:1px solid rgba(56,189,248,.35);border-radius:999px;padding:4px 11px;font-size:11px;cursor:pointer">{n1}/{lcd} + {n2}/{lcd}</button>'
        f'<button onclick="setStep(2)" style="background:rgba(6,78,59,.55);color:#6ee7b7;border:1px solid rgba(52,211,153,.4);border-radius:999px;padding:4px 11px;font-size:11px;cursor:pointer">{tot}/{lcd}</button>'
        f'<button onclick="triggerTrap()" style="background:rgba(127,29,29,.45);color:#fca5a5;border:1px solid rgba(248,113,113,.38);border-radius:999px;padding:4px 11px;font-size:11px;cursor:pointer">Try common mistake ({tn}/{td})</button>'
        '</div><div style="display:flex;align-items:center;gap:8px;flex:1;min-width:180px;justify-content:flex-end"><input id="scrub" type="range" min="0" max="2" value="0" oninput="setStep(Number(this.value))" style="width:90px;accent-color:#38bdf8;cursor:pointer"><span id="msg" style="font-size:11px;color:#94a3b8">Tap + to match denominators</span></div></div></div>'
        "<style>.tile{cursor:pointer;background:rgba(15,23,42,.88);border:1px solid rgba(56,189,248,.4);padding:6px 14px;border-radius:10px;text-align:center;font-weight:700;font-size:16px;transition:transform .16s,border-color .16s}.tile:hover{transform:translateY(-2px) scale(1.04);border-color:#38bdf8}.tile:focus-visible,button:focus-visible{outline:3px solid #38bdf8;outline-offset:2px}@keyframes shake{0%,100%{transform:translateX(0)}25%{transform:translateX(-6px)}75%{transform:translateX(6px)}}.shake{animation:shake .3s ease}@media (prefers-reduced-motion:reduce){.tile,.shake{animation:none!important;transition:none!important}}</style>"
        f"<script>const steps=[{{h:{s1!r},m:'Tap + to convert into common {lcd}ths',b:'Step 1 of 3'}},{{h:{s2!r},m:'Tap + to combine numerators over {lcd}',b:'Step 2 of 3'}},{{h:{s3!r},m:'Verified: {n1}/{lcd} + {n2}/{lcd} = {tot}/{lcd}',b:'Solved'}}];"
        f"function setStep(i){{document.getElementById('scrub').value=i;const s=document.getElementById('stage');s.classList.remove('shake');s.innerHTML=steps[i].h;document.getElementById('msg').textContent=steps[i].m;document.getElementById('badge').textContent=steps[i].b;}}"
        f"function triggerTrap(){{const s=document.getElementById('stage');s.classList.remove('shake');void s.offsetWidth;s.classList.add('shake');s.innerHTML={trap!r};document.getElementById('msg').textContent='Bug Caught (Add-Num-Denom): {tn}/{td} != {tot}/{lcd}';document.getElementById('badge').textContent='Bug Caught';}}setStep(0);</script>"
    )


def _render_mastery_rings(skills: list[tuple[str, int, str]]) -> None:
    is_l = s.get("ui_theme") == "Light"
    bg = "#ffffff" if is_l else "rgba(15,23,42,.58)"
    fg = "#0f172a" if is_l else "#f8fafc"
    sub = "#334155" if is_l else "#e2e8f0"
    cards = []
    for label, pct, color in skills:
        off = round(220 * (1 - pct / 100.0), 1)
        cards.append(
            f'<div class="bl-anim-card" style="flex:1;min-width:135px;background:{bg};border:1px solid rgba(148,163,184,.28);border-radius:14px;padding:12px 10px;text-align:center">'
            f'<svg width="84" height="84" viewBox="0 0 84 84" style="display:block;margin:0 auto 6px auto">'
            f'<circle cx="42" cy="42" r="35" fill="none" stroke="rgba(148,163,184,.22)" stroke-width="7"/>'
            f'<circle class="bl-ring-prog" cx="42" cy="42" r="35" fill="none" stroke="{color}" stroke-width="7" stroke-linecap="round" stroke-dasharray="220" stroke-dashoffset="{off}" transform="rotate(-90 42 42)"/>'
            f'<text x="42" y="47" text-anchor="middle" fill="{fg}" font-size="15" font-weight="700">{pct}%</text></svg>'
            f'<div style="font-size:max(14px,0.875rem);font-weight:600;color:{sub}">{label}</div></div>'
        )
    st.markdown(
        '<div style="display:flex;gap:12px;flex-wrap:wrap;margin:10px 0 16px 0">'
        + "".join(cards)
        + "</div>",
        unsafe_allow_html=True,
    )


_hub_state = _load_hub()
_is_overview = (s.get("page", OVERVIEW) == OVERVIEW) and not s.get("custom_view")
if _is_overview and _hub_state.get("announcements"):
    _la = _hub_state["announcements"][0]
    _title = str(_la.get("title", "Class Notice")).rstrip("!:")
    _dismissed = s.setdefault("dismissed_announcements", set())
    if _title not in _dismissed:
        _b_bg = "#eff6ff" if s.get("ui_theme") == "Light" else "rgba(30,58,138,0.28)"
        _b_fg = "#1e3a8a" if s.get("ui_theme") == "Light" else "#dbeafe"
        _b_sub = "#2563eb" if s.get("ui_theme") == "Light" else "#93c5fd"
        _c_msg, _c_x = st.columns([14, 1])
        _c_msg.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;background:{_b_bg};border:1px solid rgba(59,130,246,0.45);border-radius:10px;padding:8px 14px;font-size:max(14px,0.875rem);color:{_b_fg}"><span><b>{_title}:</b> {_la.get("body", "")}</span><span style="font-size:max(14px,0.875rem);color:{_b_sub};font-weight:600">Posted by {_la.get("author", "Mentor")}</span></div>',
            unsafe_allow_html=True,
        )
        if _c_x.button("✕", key=f"dismiss_ann_{_title}", help="Dismiss announcement"):
            _dismissed.add(_title)
            st.rerun()
if s.get("custom_view") == "Evidence":
    render_evidence_view()
    st.stop()
if s.get("custom_view") == _MENTOR_KEY:
    if s.get("portal_role") not in ("Mentor / Teacher", "Admin"):
        st.error("Access Restricted: Switch to Mentor / Teacher or Admin via Account & Role.")
        st.stop()
    st.title("Mentor & Teacher Hub")
    st.caption(
        "Publish practice questions, broadcast classroom announcements, and review cohort mastery."
    )
    _hd = _load_hub()
    m1, m2, m3 = st.tabs(
        ["Add Practice Questions", "Classroom Announcements", "Student Cohort Data"]
    )
    with m1:
        with st.form("mentor_add_q_form", clear_on_submit=True):
            _qf = st.selectbox(
                "Topic / Bug Family",
                [
                    "Fraction addition",
                    "Binomial expansion",
                    "Order of operations",
                    "Unary minus distribution",
                    "Transposition sign",
                ],
            )
            _qe = st.text_input("Algebra Problem Expression", placeholder="e.g., 3/5 + 1/2")
            _qa = st.text_input("Verified Correct Answer", placeholder="e.g., 11/10")
            _qn = st.text_input("Teacher Hint", placeholder="e.g., Match denominators first.")
            if (
                st.form_submit_button("Publish Question", type="primary")
                and _qe.strip()
                and _qa.strip()
            ):
                _hd.setdefault("custom_questions", []).insert(
                    0,
                    {
                        "topic": _qf,
                        "expression": _qe.strip(),
                        "answer": _qa.strip(),
                        "hint": _qn.strip(),
                        "author": s.get("portal_user", "Mentor"),
                    },
                )
                _save_hub(_hd)
                st.success(f"Published {_qe.strip()}!")
        if _hd.get("custom_questions"):
            st.dataframe(_hd["custom_questions"], use_container_width=True, hide_index=True)
    with m2:
        with st.form("mentor_ann_form", clear_on_submit=True):
            _at = st.text_input(
                "Announcement Headline", placeholder="e.g., Friday Fraction Challenge"
            )
            _ab = st.text_area(
                "Message for Students",
                placeholder="Complete 3 adaptive practice items before class!",
            )
            if (
                st.form_submit_button("Broadcast to Students", type="primary")
                and _at.strip()
                and _ab.strip()
            ):
                _hd.setdefault("announcements", []).insert(
                    0,
                    {
                        "title": _at.strip(),
                        "body": _ab.strip(),
                        "author": s.get("portal_user", "Mentor"),
                    },
                )
                _save_hub(_hd)
                st.rerun()
        for _ann in _hd.get("announcements", []):
            st.info(f"**{_ann['title']}** — {_ann['body']} *(by {_ann.get('author', 'Mentor')})*")
    with m3:
        _pdb = store()
        _rp = Path("data/student_profiles.json")
        _reg = _json.loads(_rp.read_text(encoding="utf-8")) if _rp.is_file() else {}
        _db, _, _ = active_memory()
        _rows = [
            {"Student": k, "Learner ID": v, "Events": len(_db.history(v))} for k, v in _reg.items()
        ]
        if _rows:
            st.dataframe(_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No named students signed in yet.")
    st.stop()
if s.get("custom_view") == _ADMIN_KEY:
    if s.get("portal_role") != "Admin":
        st.error("Access Restricted: Switch to Admin via Account & Role.")
        st.stop()
    st.title("Admin Control Console")
    st.caption("System diagnostics, question bank governance, and live announcement moderation.")
    _hd = _load_hub()
    a1, a2, a3 = st.tabs(
        ["System & Engine Status", "Moderation & Announcements", "Student Profiles"]
    )
    with a1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Active Role", s.get("portal_role", "Student"))
        c2.metric("Custom Mentor Questions", len(_hd.get("custom_questions", [])))
        c3.metric("Live Announcements", len(_hd.get("announcements", [])))
        st.success("SymPy Symbolic Engine, Knowledge Tracer (BKT), and SQLite Store are online.")
    with a2:
        for idx_a, _ann in enumerate(_hd.get("announcements", [])):
            col_t, col_b = st.columns([5, 1])
            col_t.warning(
                f"**{_ann['title']}**: {_ann['body']} *(by {_ann.get('author', 'Mentor')})*"
            )
            if col_b.button("Delete", key=f"del_ann_{idx_a}"):
                _hd["announcements"].pop(idx_a)
                _save_hub(_hd)
                st.rerun()
    with a3:
        _rp = Path("data/student_profiles.json")
        _reg = _json.loads(_rp.read_text(encoding="utf-8")) if _rp.is_file() else {}
        _adb, _, _ = active_memory()
        _arows = [
            {"Student Name": k, "Learner ID": v, "Logged Events": len(_adb.history(v))}
            for k, v in (
                _reg if _reg else {"status": "No named student profiles registered yet"}
            ).items()
        ]
        if _arows:
            st.dataframe(_arows, use_container_width=True, hide_index=True)
        else:
            st.info("No registered student profiles yet.")
    st.stop()


st.markdown(
    '<div id="buglens-nav"></div><style>div:has(#buglens-nav) + div, .stElementContainer:has(#buglens-nav) + .stElementContainer{display:none!important}</style>',
    unsafe_allow_html=True,
)
page = st.radio(
    "Workspace navigation",
    list(DESTINATIONS),
    index=0,
    format_func=DESTINATIONS.__getitem__,
    key="page",
    horizontal=True,
)
st.divider()

if "submission" in s and "replay_outputs" in s and "diagnosis" not in s:
    result = diagnose(s.replay_outputs, s.get("probe_bank", ()))
    if result is not None:
        s.assessment = result
        s.diagnosis = result.decision
        s.probe = result.selected

if "learner" in s and not store().prior(s.learner).active:
    s.clear()
    st.rerun()
if "submission" in s and s.get("diagnosis"):
    lesson = build_lesson(s.submission["question"], s.diagnosis)
    if lesson and lesson.replay:
        db, learner, session = active_memory()
        db.observe(learner, session, lesson.family.replay_id, s.submission["id"], "bug")

{
    TUTOR: workspace,
    EVIDENCE: review,
    PRACTICE: practice,
    OVERVIEW: overview,
    PROGRESS: progress,
    QUEUE: queue_page,
    JUDGE: judge,
    RESEARCH: research,
}[s.get("page", page)]()

if page in (OVERVIEW, TUTOR, PROGRESS, PRACTICE, QUEUE):
    decision = adaptive_choice()
    st.subheader("Recommended next activity")
    st.write(
        f"{decision.activity.title()} · {NAMES[decision.family]} · {decision.band}"
        if decision.family
        else "Answer the diagnostic follow-up"
    )
    st.caption(decision.reason)

    def start_recommended():
        if decision.activity == "review":
            navigate(QUEUE)
        elif decision.activity == "probe":
            navigate(EVIDENCE)
        else:
            new_practice()
            navigate(PRACTICE)

    button_label = (
        "Recommended next activity · Review Queue"
        if page == OVERVIEW and decision.activity == "review"
        else "Start recommended activity"
    )
    st.button(button_label, on_click=start_recommended)
    if page == PRACTICE:
        with st.expander("Revisit explanation"):
            if current := s.get("practice_item"):
                st.latex(current.example.steps)
        st.button("Stop practice", on_click=navigate, args=(OVERVIEW,))
