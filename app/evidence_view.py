from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from evidence_charts import (
    render_ablation_chart,
    render_confusion_matrices,
    render_ece_comparison,
    render_sim_contrasts,
)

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
    return f"{val:.{digits}f}" if isinstance(val, float) else str(val)


def _fmt_ci(ci: Any, digits: int = 3) -> str:
    if isinstance(ci, list) and len(ci) == 2:
        return f"95% CI [{_fmt(ci[0], digits)}, {_fmt(ci[1], digits)}]"
    return "CI not computed"


def _base_f1(baselines: dict[str, Any] | None, name: str) -> str:
    models = (baselines or {}).get("models") if isinstance(baselines, dict) else None
    entry = models.get(name) if isinstance(models, dict) else None
    val = ((entry or {}).get("metrics") or {}).get("macro_f1") if isinstance(entry, dict) else None
    return _fmt(val, 4) if isinstance(val, (int, float)) else "not computed"


def render_evidence_view() -> None:
    st.title("Evidence")
    test_meta = _load_json(REPORTS / "test_status.json")
    if isinstance(test_meta, dict) and "passed" in test_meta:
        st.caption(
            f"pytest: {test_meta['passed']} passed · parent={test_meta.get('git_commit', 'not recorded')}"
        )

    metrics = _load_json(REPORTS / "metrics.json")
    stress = _load_json(REPORTS / "stress_test.json")
    baselines = _load_json(REPORTS / "baselines.json")
    sim = _load_json(REPORTS / "simulation_summary.json")
    sim_cfg = _load_json(REPORTS / "simulation_config.json")

    m = metrics if isinstance(metrics, dict) else {}
    st_blk = (stress or {}).get("stress") if isinstance(stress, dict) else {}
    st_m = st_blk.get("metrics") if isinstance(st_blk, dict) else {}
    st_ci = st_blk.get("ci_95") if isinstance(st_blk, dict) else {}
    ceil_m = (
        ((stress or {}).get("ceiling") or {}).get("metrics") if isinstance(stress, dict) else {}
    )
    sc = sim_cfg if isinstance(sim_cfg, dict) else {}

    top1 = st_m.get("top1_accuracy")
    stress_f1 = st_m.get("macro_f1")
    abstain = st_m.get("abstention_rate")
    tau, tp, tc = m.get("tau_teach"), m.get("teach_precision"), m.get("teach_coverage")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stress top-1", _fmt(top1, 4) if isinstance(top1, (int, float)) else "Not computed")
    c1.caption(
        f"Held-out synthetic · seed={stress.get('seed')} · n={stress.get('n')} · {_fmt_ci(st_ci.get('top1_accuracy'), 4)}"
        if isinstance(stress, dict)
        else "Not computed — reports/stress_test.json missing"
    )
    c2.metric(
        "Stress macro-F1",
        _fmt(stress_f1, 4) if isinstance(stress_f1, (int, float)) else "Not computed",
    )
    c2.caption(
        f"Held-out synthetic · ceiling={_fmt(ceil_m.get('macro_f1'), 4)} · {_fmt_ci(st_ci.get('macro_f1'), 4)}"
    )
    c3.metric(
        "Stress abstention",
        _fmt(abstain, 4) if isinstance(abstain, (int, float)) else "Not computed",
    )
    c3.caption(f"Held-out synthetic · {_fmt_ci(st_ci.get('abstention_rate'), 4)}")
    c4.metric(
        f"TEACH prec. / cov. (τ={_fmt(tau, 2)})" if tau is not None else "TEACH prec. / cov.",
        f"{_fmt(tp, 2)} / {_fmt(tc, 3)}"
        if isinstance(tp, (int, float)) and isinstance(tc, (int, float))
        else "Not computed",
    )
    c4.caption("Held-out synthetic · reports/metrics.json (CI not exported)")

    st.caption(
        "Stress perturbs held-out templates with random slips (~18%), space-stripping decay, and bug+slip combos. "
        f"Macro-F1 baselines (same split): majority={_base_f1(baselines, 'majority')}, "
        f"random={_base_f1(baselines, 'random')}, replay_only={_base_f1(baselines, 'replay_only')}, "
        f"fused={_base_f1(baselines, 'fused')}."
    )
    st.caption(
        "Simulator turn-10 residual error and turns-to-clear: Not computed — keys absent in "
        f"simulation_summary.json (cohort={sc.get('cohort', 'none')}, sessions={sc.get('sessions', 'none')})."
    )

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**What this proves**")
        st.write("- Symbolic replay separates buggy rules from valid algebra on covered forms.")
        st.write("- Policy abstains or probes instead of teaching when confidence stays below τ.")
        st.write(
            "- Stress testing exposes template-shift fragility instead of hiding behind a ceiling."
        )
    with right.container(border=True):
        st.markdown("**What this does NOT prove**")
        st.write("- No real classroom data; learner traces are synthetic / simulated.")
        st.write("- Synthetic or hand-set parameters, not fit on student logs.")
        st.write("- Closed 5-bug taxonomy; unmodelled errors fall outside.")
        st.write("- Eedi transfer test and ~150-item human gold set (κ): not completed.")
        st.write("- No neural model in the shipped build (replay-only equals fused on stress).")
        st.write(
            "- Simulated study: targeted-vs-random normalized gain CI includes zero while recurrence drops."
        )

    render_ablation_chart(baselines if isinstance(baselines, dict) else None)
    render_ece_comparison(m, stress if isinstance(stress, dict) else None)
    render_confusion_matrices(stress if isinstance(stress, dict) else None)
    st.info(
        "Risk–coverage curve: Not computed — per-item threshold sweep is not exported in /reports."
    )
    render_sim_contrasts(sim if isinstance(sim, dict) else None)

    with st.expander("Raw /reports JSON", expanded=False):
        for rel, data in (
            ("stress_test.json", stress),
            ("baselines.json", baselines),
            ("metrics.json", metrics),
            ("simulation_summary.json", sim),
        ):
            if data is not None:
                st.markdown(f"**reports/{rel}**")
                st.json(data)
