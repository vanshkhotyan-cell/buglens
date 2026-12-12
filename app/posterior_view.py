from __future__ import annotations

import math
from typing import Any

import streamlit as st

ORDER = (
    "fraction_add",
    "binomial_expand",
    "operator_precedence",
    "unary_minus_distrib",
    "transposition_sign",
    "SLIP",
    "NONE",
)


import re


def _clean_frac(text: str) -> str:
    return re.sub(r"\\(?:d|t)?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", str(text))


def _entropy_bits(dist: dict[str, float]) -> float:
    total = sum(v for v in dist.values() if v > 0)
    if total <= 0:
        return 0.0
    return -sum((v / total) * math.log2(v / total) for v in dist.values() if v > 0)


def _bar_html(
    label: str, prior: float | None, post: float, highlight: bool, n_hyps: int = 6
) -> str:
    post_pct = max(0.0, min(100.0, post * 100.0))
    fill = "#f59e0b" if highlight else "#3b82f6"
    tick = ""
    prior_txt = f"uniform 1/{max(n_hyps, 1)}"
    if prior is not None:
        prior_pct = max(0.0, min(100.0, prior * 100.0))
        prior_txt = f"{prior_pct:.1f}%"
        tick = (
            f'<div style="position:absolute;left:{prior_pct:.1f}%;top:-2px;'
            'width:2px;height:14px;background:#f8fafc;"></div>'
        )
    return (
        f'<div style="margin:6px 0;">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.84rem;">'
        f"<span>{label}</span>"
        f"<span>{prior_txt} → <b>{post_pct:.1f}%</b></span></div>"
        f'<div style="position:relative;height:10px;background:#1e293b;border-radius:5px;">'
        f'<div style="width:{post_pct:.1f}%;height:10px;background:{fill};border-radius:5px;"></div>'
        f"{tick}</div></div>"
    )


def render_posterior_panel(
    decision: Any,
    result: Any = None,
    prior_map: dict[str, float] | None = None,
    lesson: Any = None,
    replays: list[Any] | None = None,
) -> None:
    if not decision or not getattr(decision, "posterior", None):
        with st.container(border=True):
            st.write("No active attempt yet.")
            if st.button("Run example", type="primary", key="pv_run_example"):
                from demo_flow import MANUAL_PRESETS, run_attempt_payload

                payload = run_attempt_payload(MANUAL_PRESETS[0])
                st.session_state.update(payload)
                st.rerun()
        return
    post: dict[str, float] = dict(decision.posterior)
    keys = [k for k in ORDER if k in post] + [k for k in post if k not in ORDER]
    top_bug = getattr(decision, "top_bug_id", None) or max(post, key=post.get)
    tau = getattr(decision, "threshold", getattr(decision, "tau", 0.55))
    action = getattr(decision, "action", "ABSTAIN")

    h_after = _entropy_bits(post)
    h_before = _entropy_bits(prior_map) if prior_map else math.log2(max(len(post), 1))

    c1, c2, c3 = st.columns(3)
    c1.metric("Entropy", f"{h_before:.2f} → {h_after:.2f} bits")
    c2.metric("Detected", str(top_bug), f"{post.get(top_bug, 0.0) * 100:.1f}%", delta_color="off")
    c3.metric("Policy (τ)", f"{action} · τ = {tau:.2f}")

    st.markdown(
        "".join(
            _bar_html(k, prior_map.get(k) if prior_map else None, post[k], k == top_bug, len(keys))
            for k in keys
        ),
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Flawed steps (your path)**")
        matched = next((r for r in (replays or []) if getattr(r, "matches_student", False)), None)
        steps = getattr(matched, "trace_steps", None) or (
            getattr(lesson.replay, "trace_steps", None) if lesson and lesson.replay else None
        )
        if steps:
            for step in steps:
                st.write(f"- {_clean_frac(step)}")
        else:
            st.caption("No replayed buggy derivation matched this attempt.")

    with right.container(border=True):
        st.markdown("**Correct steps (target)**")
        if lesson and getattr(lesson, "original", None):
            st.latex(lesson.original.steps)
            _ans = (
                getattr(lesson.original, "answer", None)
                or getattr(lesson.original, "target", None)
                or getattr(lesson.original, "result", None)
                or getattr(lesson.original, "expected", None)
            )
            if _ans is not None:
                st.caption(f"Target answer: **{_ans}**")
        else:
            st.caption("Target derivation appears once a lesson resolves.")

    if action == "PROBE":
        from probe_demo import render_probe_resolution

        render_probe_resolution(result, post)
        cands = getattr(result, "candidates", None) or ()
        top_eig = getattr(cands[0], "eig", None) if cands else None
        eig_txt = f"{top_eig:.3f} bits" if isinstance(top_eig, (int, float)) else "unavailable"
        st.caption(
            f"Why this problem: PROBE selected (top EIG = {eig_txt}) to separate rival hypotheses."
        )
    elif action == "TEACH":
        st.caption(
            "Why this problem: TEACH passed τ; follow-up items check target answer ≠ target bug ≠ rival bugs."
        )

    likes = getattr(result, "likelihoods", None) or {}
    sym_c = getattr(result, "symbolic_scores", None) or {}
    neu_c = getattr(result, "neural_scores", None) or {}
    norm_z = getattr(result, "normalizing_constant", None)

    with st.expander("Debug view · Bayes update", expanded=False):
        rows = []
        for k in keys:
            pr = prior_map.get(k) if prior_map else None
            lk = likes.get(k)
            prod = (
                pr * lk if isinstance(pr, (int, float)) and isinstance(lk, (int, float)) else None
            )
            rows.append(
                {
                    "Hypothesis": k,
                    "Prior P(H)": f"{pr:.4f}" if isinstance(pr, (int, float)) else "—",
                    "Likelihood L(y|H)": f"{lk:.4f}" if isinstance(lk, (int, float)) else "—",
                    "Prior×L": f"{prod:.4f}" if isinstance(prod, (int, float)) else "—",
                    "Posterior": f"{post[k]:.4f}",
                    "Symbolic": f"{sym_c[k]:.3f}"
                    if isinstance(sym_c.get(k), (int, float))
                    else "—",
                    "Neural": f"{neu_c[k]:.3f}" if isinstance(neu_c.get(k), (int, float)) else "—",
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)
        z_txt = f"{norm_z:.5f}" if isinstance(norm_z, (int, float)) else "not exposed by adapter"
        st.caption(f"Normalizing constant Z: {z_txt}")
