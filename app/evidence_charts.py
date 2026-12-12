from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

_BG = "#0b1020"
_SURFACE = "#121a30"
_TEXT = "#e2e8f0"
_MUTED = "#94a3b8"
_ACCENT = "#14b8a6"
_AMBER = "#f59e0b"
_SLATE = "#64748b"


def _dark_ax(ax: Any) -> None:
    ax.set_facecolor(_SURFACE)
    ax.tick_params(colors=_TEXT, labelsize=8.5)
    ax.xaxis.label.set_color(_TEXT)
    ax.yaxis.label.set_color(_TEXT)
    ax.title.set_color(_TEXT)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


def render_ablation_chart(baselines: dict[str, Any] | None) -> None:
    models = (baselines or {}).get("models") if isinstance(baselines, dict) else None
    if not isinstance(models, dict):
        st.info("Not computed — reports/baselines.json missing.")
        return

    order = ("majority", "random", "replay_only", "fused", "tfidf_logreg")
    labels, vals, err_lo, err_hi = [], [], [], []
    for k in order:
        entry = models.get(k)
        if not isinstance(entry, dict) or "metrics" not in entry:
            continue
        f1 = float(entry["metrics"]["macro_f1"])
        ci = (entry.get("ci_95") or {}).get("macro_f1", [f1, f1])
        labels.append(k)
        vals.append(f1)
        err_lo.append(max(0.0, f1 - float(ci[0])))
        err_hi.append(max(0.0, float(ci[1]) - f1))

    if not labels:
        st.info("Not computed — no scored baselines in reports/baselines.json.")
        return

    fig, ax = plt.subplots(figsize=(7.2, 3.2), facecolor=_BG)
    _dark_ax(ax)
    colors = [
        _AMBER if lbl == "fused" else (_ACCENT if lbl == "tfidf_logreg" else _SLATE)
        for lbl in labels
    ]
    ax.bar(labels, vals, color=colors, width=0.55)
    ax.errorbar(
        labels, vals, yerr=[err_lo, err_hi], fmt="none", ecolor=_TEXT, elinewidth=1.1, capsize=3
    )
    if "majority" in labels:
        ax.axhline(
            vals[labels.index("majority")],
            color=_MUTED,
            linestyle=":",
            linewidth=1.0,
            label="majority",
        )
    if "random" in labels:
        ax.axhline(
            vals[labels.index("random")],
            color="#38bdf8",
            linestyle="--",
            linewidth=1.0,
            label="random",
        )
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Macro-F1 (95% CI)")
    ax.set_title("Held-out stress ablations")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        labelcolor=_TEXT,
        fontsize=8.5,
    )
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Fused matches replay-only (no neural reranker ships); TF-IDF memorizes template syntax without deriving steps."
    )


def render_ece_comparison(metrics: dict[str, Any] | None, stress: dict[str, Any] | None) -> None:
    pts: list[tuple[str, float]] = []
    if isinstance(metrics, dict) and isinstance(metrics.get("ece_10bin"), (int, float)):
        pts.append(("metrics.json", float(metrics["ece_10bin"])))
    for label, key in (("Ceiling", "ceiling"), ("Stress", "stress")):
        val = (
            ((stress or {}).get(key) or {}).get("metrics", {}).get("ece_10bin")
            if isinstance(stress, dict)
            else None
        )
        if isinstance(val, (int, float)):
            pts.append((label, float(val)))
    if not pts:
        st.info("Not computed — no ECE values found in /reports.")
        return

    fig, ax = plt.subplots(figsize=(6.4, 2.8), facecolor=_BG)
    _dark_ax(ax)
    ax.bar(
        [p[0] for p in pts],
        [p[1] for p in pts],
        color=[_SLATE, _ACCENT, _AMBER][: len(pts)],
        width=0.45,
    )
    ax.set_ylabel("ECE (10-bin, lower better)")
    ax.set_title("Reported ECE across splits")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Bin-level reliability arrays are not exported in /reports, so this compares reported 10-bin ECE."
    )


def render_confusion_matrices(stress: dict[str, Any] | None) -> None:
    if not isinstance(stress, dict):
        st.info("Not computed — reports/stress_test.json missing.")
        return
    c1, c2 = st.columns(2)
    for col, title, block in (
        (c1, "Ceiling confusion", (stress.get("ceiling") or {}).get("confusion")),
        (c2, "Stress confusion", (stress.get("stress") or {}).get("confusion")),
    ):
        with col:
            st.markdown(f"**{title}**")
            if isinstance(block, dict) and block:
                cols = sorted({k for row in block.values() for k in row})
                st.dataframe(
                    [{"Gold": g, **{c: int(r.get(c, 0)) for c in cols}} for g, r in block.items()],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Not computed — confusion matrix missing.")
    st.caption(
        "Held-out perturbations shift mass from diagonal hits into ABSTAIN and cross-family misses."
    )


def render_sim_contrasts(sim: dict[str, Any] | None) -> None:
    contrasts = (sim or {}).get("contrasts") if isinstance(sim, dict) else None
    if not isinstance(contrasts, list) or not contrasts:
        st.info("Not computed — reports/simulation_summary.json has no contrasts.")
        return
    rows = []
    for r in contrasts:
        if not isinstance(r, dict):
            continue
        lbl = str(r.get("contrast") or r.get("name") or f"{r.get('a', '?')} vs {r.get('b', '?')}")
        metric = str(r.get("metric", ""))
        est = r.get("diff", r.get("estimate", r.get("mean")))
        if isinstance(est, (int, float)) and any(
            t in f"{lbl} {metric}".lower() for t in ("gain", "recurr")
        ):
            rows.append((f"{lbl} ({metric})" if metric else lbl, float(est)))
    if not rows:
        st.info(
            "Not computed — gain/recurrence contrast keys were not matched in simulation_summary.json."
        )
        return
    rows = rows[:8]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), facecolor=_BG)
    _dark_ax(ax)
    ax.barh(
        [x[0] for x in rows],
        [x[1] for x in rows],
        color=[_ACCENT if x[1] >= 0 else _AMBER for x in rows],
        height=0.55,
    )
    ax.axvline(0.0, color=_TEXT, linestyle="--", linewidth=0.9)
    ax.set_xlabel("Contrast estimate")
    ax.set_title("Simulated study contrasts")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Targeted practice reduces specific-bug recurrence even when normalized gain overlaps zero vs. same-topic practice."
    )
