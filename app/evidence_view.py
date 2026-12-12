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


def _fmt(val: Any, digits: int = 3) -> str:
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return "—"


def _pick_sim_value(sim: dict[str, Any] | None, keys: tuple[str, ...]) -> Any:
    if not isinstance(sim, dict):
        return None
    for bucket in ("contrasts", "groups"):
        items = sim.get(bucket)
        if not isinstance(items, list):
            continue
        for row in items:
            if not isinstance(row, dict):
                continue
            for k in keys:
                if k in row and isinstance(row[k], (int, float)):
                    return row[k]
    return None


def render_evidence_view() -> None:
    st.title("Evidence")
    test_meta = _load_json(REPORTS / "test_status.json")
    if isinstance(test_meta, dict) and "passed" in test_meta:
        st.caption(
            f"pytest: {test_meta['passed']} passed · commit={test_meta.get('git_commit', '—')}"
        )
    st.caption("Reads strictly from reports/*.json. Unbound fields stay — rather than guessed.")

    metrics = _load_json(REPORTS / "metrics.json")
    sim = _load_json(REPORTS / "simulation_summary.json")
    sim_cfg = _load_json(REPORTS / "simulation_config.json")
    bench = _load_json(REPORTS / "final_acceptance" / "benchmark.json")

    m = metrics if isinstance(metrics, dict) else {}
    s = sim if isinstance(sim, dict) else {}
    sc = sim_cfg if isinstance(sim_cfg, dict) else {}

    tau = m.get("tau_teach")
    tp = m.get("teach_precision")
    tc = m.get("teach_coverage")
    macro_f1 = m.get("macro_f1")
    maj_f1 = m.get("majority_baseline_macro_f1")
    ece = m.get("ece_10bin")

    unres = _pick_sim_value(s, ("unresolved_bug_rate_turn10", "unresolved_rate"))
    turns = _pick_sim_value(s, ("turns_to_eliminate", "mean_turns_to_clear"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Macro-F1 (replay mode)",
        _fmt(macro_f1, 4),
        f"majority {_fmt(maj_f1, 4)}" if maj_f1 is not None else None,
        delta_color="off",
    )
    c1.caption("Held-out synthetic templates · reports/metrics.json (not non-circular stress)")

    c2.metric("Unresolved @ turn 10", _fmt(unres, 3) if unres is not None else "Not completed")
    c2.caption("Key not exposed in simulation_summary.json.")
    c2.caption(
        f"Synthetic / simulated · cohort={sc.get('cohort', '—')} · seeds={len(sc.get('seeds', [])) or '—'}"
    )

    c3.metric("Turns to clear bug", _fmt(turns, 2) if turns is not None else "Not completed")
    c3.caption("Key not exposed in simulation_summary.json.")
    c3.caption(
        f"Synthetic / simulated · sessions={sc.get('sessions', '—')} · budget={sc.get('budget', '—')}"
    )

    c4.metric(
        f"TEACH prec. / cov. (τ={_fmt(tau, 2)})",
        f"{_fmt(tp, 2)} / {_fmt(tc, 3)}" if tp is not None and tc is not None else "—",
    )
    c4.caption(
        f"Held-out synthetic templates · probe={_fmt(m.get('probe_rate'), 3)} · abstain={_fmt(m.get('abstain_rate'), 3)}"
    )

    st.caption(
        f"reports/metrics.json mode={m.get('mode', '—')} · "
        f"top2={_fmt(m.get('top2_accuracy'), 4)} · "
        f"ECE(10-bin)={_fmt(ece, 4)} · "
        f"post-probe resolution={_fmt(m.get('post_probe_resolution_rate'), 2)}"
    )

    st.info(
        "Eedi transfer test: **not completed**. "
        "~150-answer hand-labelled gold set + Cohen's κ: **not completed**."
    )

    with st.expander("Loaded /reports artifacts", expanded=True):
        for label, rel, data in (
            ("Metrics", "metrics.json", metrics),
            ("Simulation summary", "simulation_summary.json", sim),
            ("Simulation config", "simulation_config.json", sim_cfg),
            ("Acceptance benchmark", "final_acceptance/benchmark.json", bench),
        ):
            if data is None:
                continue
            st.markdown(f"**{label}** (`reports/{rel}`)")
            if isinstance(data, dict):
                scalars = {k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))}
                if scalars:
                    st.dataframe(
                        [{"Metric": k, "Value": str(v)} for k, v in scalars.items()],
                        use_container_width=True,
                        hide_index=True,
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
        st.write("- `reports/metrics.json` is not a non-circular out-of-model stress suite.")
        st.write(
            "- Simulated study: targeted practice cuts recurrence of the specific bug even "
            "when overall normalized gain overlaps zero against same-topic practice."
        )
