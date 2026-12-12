from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _pick_report(*candidates: str) -> tuple[str | None, dict[str, Any] | list[Any] | None]:
    for rel in candidates:
        p = REPORTS / rel
        data = _load_json(p)
        if data is not None:
            return rel, data
    return None, None


def _meta_caption(data: Any, fallback_prov: str) -> str:
    if not isinstance(data, dict):
        return f"Provenance: {fallback_prov}"
    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    seed = data.get("seed", cfg.get("seed", "—"))
    n = data.get("n", cfg.get("n", "—"))
    rev = str(data.get("git_commit", cfg.get("git_commit", "—")))[:7]
    prov = data.get("provenance", fallback_prov)
    return f"{prov} · seed={seed} · n={n} · commit={rev}"


def render_evidence_view() -> None:
    st.title("Evidence")
    st.caption(
        "Reads strictly from reports/*.json. Missing metrics stay blank rather than guessed."
    )

    eval_rel, eval_data = _pick_report(
        "final_evaluation/summary.json",
        "final_evaluation/metrics.json",
        "final_evaluation/results.json",
    )
    sim_rel, sim_data = _pick_report(
        "sim_learners/summary.json",
        "sim_learners/results.json",
        "simulated_study/summary.json",
    )
    acc_rel, acc_data = _pick_report("final_acceptance/benchmark.json")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stress-test top-1", "—")
    c1.caption("Held-out synthetic templates")
    c2.metric("Unresolved @ turn 10", "—")
    c2.caption("Synthetic / simulated · EIG vs random")
    c3.metric("Turns to clear bug", "—")
    c3.caption("Synthetic / simulated · EIG vs random")
    c4.metric("TEACH precision / cov.", "—")
    c4.caption("Held-out synthetic templates")

    st.info(
        "Eedi transfer test: **not completed**. "
        "~150-answer hand-labelled gold set + Cohen's κ: **not completed**."
    )

    with st.expander("Loaded /reports artifacts", expanded=True):
        found = [
            (label, rel, data)
            for label, rel, data in (
                ("Final evaluation", eval_rel, eval_data),
                ("Simulated learners", sim_rel, sim_data),
                ("Acceptance benchmark", acc_rel, acc_data),
            )
            if rel is not None
        ]
        if not found:
            st.warning("No known summary JSONs matched in reports/.")
        for label, rel, data in found:
            st.markdown(f"**{label}** (`reports/{rel}`)")
            prov = (
                "Synthetic / simulated"
                if label == "Simulated learners"
                else "Held-out synthetic templates"
            )
            st.caption(_meta_caption(data, prov))
            if isinstance(data, dict):
                scalars = {k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))}
                if scalars:
                    st.dataframe(
                        [{"Metric": k, "Value": str(v)} for k, v in scalars.items()],
                        use_container_width=True,
                        hide_index=True,
                    )

    st.subheader("Generator diversity check (live SymPy verifier)")
    st.caption(
        "Target: ≥40 distinct fingerprints per 100 requests per family and difficulty band. "
        "Run the diversity script before quoting family counts."
    )

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**What this proves**")
        st.write("- Symbolic replay separates buggy rules from valid algebra on covered forms.")
        st.write("- Policy abstains or probes instead of teaching when confidence stays below τ.")
        st.write(
            "- Generated items can be checked against target ≠ target-bug ≠ rival-bug answers."
        )

    with right.container(border=True):
        st.markdown("**What this does NOT prove**")
        st.write("- No real classroom validation yet; learner traces are synthetic / simulated.")
        st.write("- Closed taxonomy of 5 misconception families (unmodelled errors fall outside).")
        st.write("- Prior and slip weights are hand-set or synthetic-calibrated, not Eedi-fit.")
        st.write("- Eedi transfer test and ~150-item human gold set (κ) are not completed.")
        st.write(
            "- Simulated study: targeted practice cuts recurrence of the specific bug even "
            "when overall normalized gain overlaps zero against same-topic practice."
        )
