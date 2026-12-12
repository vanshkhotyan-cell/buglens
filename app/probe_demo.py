from __future__ import annotations

import math
import streamlit as st

from demo_flow import resolve_ambig_probe


def _entropy_bits(dist: dict[str, float]) -> float:
    z = sum(v for v in dist.values() if v > 0)
    if z <= 0:
        return 0.0
    return -sum((v / z) * math.log2(v / z) for v in dist.values() if v > 0)


def compute_binary_probe_eig(posterior: dict[str, float], probe) -> float | None:
    ml = getattr(probe, "match_likelihood", None)
    if not posterior or ml is None:
        return None
    hyps = list(posterior.keys())
    lk1 = {
        h: float(ml.get(h, 0.5)) if isinstance(ml, dict) else (float(ml[i]) if i < len(ml) else 0.5)
        for i, h in enumerate(hyps)
    }
    h_prior = _entropy_bits(posterior)
    p1 = sum(posterior[h] * lk1[h] for h in hyps)
    p0 = 1.0 - p1
    exp_h = 0.0
    for py, use_bug in ((p1, True), (p0, False)):
        if py <= 1e-12:
            continue
        unnorm = {h: posterior[h] * (lk1[h] if use_bug else 1.0 - lk1[h]) for h in hyps}
        z = sum(unnorm.values())
        if z > 0:
            exp_h += py * _entropy_bits({h: v / z for h, v in unnorm.items()})
    return max(0.0, h_prior - exp_h)


def render_probe_resolution(result=None, posterior: dict[str, float] | None = None) -> None:
    from buglens.pedagogy.diagnostic_fixtures import CASES

    *_, _, bank = CASES["Ambiguous working"]
    probe = next((b for b in bank if b.template_id == "brackets"), bank[0])
    eig = compute_binary_probe_eig(posterior or {}, probe)
    eig_txt = f"{eig:.3f} bits" if isinstance(eig, float) else "not exposed"
    with st.container(border=True):
        st.markdown(f"**Ambiguous Turn 2 · EIG probe** (`top EIG = {eig_txt}`)")
        st.caption("Probe: `8 - (4 - 2)` -> student answers `2` (bracket-distribution slip).")
        if st.button("Apply probe answer (2)", key="pd_resolve_probe"):
            st.session_state["pd_resolved"] = resolve_ambig_probe(True)
        resolved = st.session_state.get("pd_resolved")
        if resolved:
            top = resolved["top_bug_id"]
            pct = resolved["posterior"][top] * 100.0
            st.success(
                f"Resolved: **{resolved['action']}** · `{top}` ({pct:.1f}%) · Z={resolved['normalizing_constant']:.4f}"
            )
