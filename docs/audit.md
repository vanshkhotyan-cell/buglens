# BugLens Finals Audit (Phase 0)

- Commit: `cf8c7ad` (`finals-polish`)
- Hardware: `AMD64 Family 23 Model 160 Stepping 0, AuthenticAMD` | Python `3.12.16`
- Measured path: `replay_attempt("2/3 + 1/4", "3/7")` + `buglens.pedagogy.diagnostic_adapter.diagnose`
- Warmed runs: `n=180` -> **p50 = 1.482 ms**, **p95 = 2.235 ms**

## Abstract Claims

| Claim | Status | Path / Evidence | Gap |
| --- | --- | --- | --- |
| Eedi transfer test | MISSING | `extra_hits=[]` | Cut unless a real dataset script is added |
| ~150-answer gold set + Cohen's kappa | MISSING | `extra_hits=[]` | Mark uncompleted or run small 2-annotator set with `n` |
| Template-split generalization | PARTIAL | `experiments/run_final_evaluation.py` | Separate held-out stress test from in-distribution ceiling |
| Abstention risk-coverage curve | PARTIAL | `experiments/run_final_evaluation.py` | Export curve points to `reports/*.json` |
| Ablations (sym / neural / fused; EIG vs random) | PARTIAL | `experiments/run_final_evaluation.py` | Add majority, random, TF-IDF+LogReg baselines + bootstrap CIs |
| SymPy generation validity & discrimination | PARTIAL | `src/buglens/pedagogy/` | Check `binomial_expand` & `transposition_sign` fingerprint diversity |
| Simulated-learner study | PARTIAL | `experiments/sim_learners.py` | Keep CI-crossing-zero gain honest; highlight recurrence drop |
| BKT tracer (held / resolved / relapse) | PARTIAL | `app/streamlit_app.py` (`active_memory`) | Expose timeline, relapse state, and review due dates |

## Model, ECE 0.0436, and Latency Truth

`DeBERTa` hits in code/docs: `[]`; `0.0436` hits: `[]`.
DeBERTa-v3-small does not execute in `<1 ms` on a laptop CPU. On this machine, symbolic replay plus `buglens.pedagogy.diagnostic_adapter.diagnose` ran at **p50 = 1.482 ms** and **p95 = 2.235 ms** (synthetic timing, not classroom traffic). Any sub-millisecond or few-millisecond figure belongs strictly to symbolic replay and lightweight prior fusion—not live transformer inference.
