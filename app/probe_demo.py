from __future__ import annotations

import streamlit as st

from demo_flow import resolve_ambig_probe


def render_probe_resolution(result=None) -> None:
    cands = getattr(result, "candidates", None) or ()
    top_eig = getattr(cands[0], "eig", None) if cands else None
    eig_txt = f"{top_eig:.3f} bits" if isinstance(top_eig, (int, float)) else "not exposed"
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
