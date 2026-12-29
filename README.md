# BugLens
**4th Place — Techfest, IIT Bombay · Perceptron Hackathon (Optiver AI Innovation Lab, Problem B)**

> Symbolic-first math diagnostic tutor for Grades 6–8 that models student misconceptions as executable SymPy programs, updates Bayesian beliefs across competing hypotheses, and chooses **TEACH**, **PROBE**, or **ABSTAIN** instead of guessing.

![BugLens Overview](docs/screenshots/overview_1920x1080.png)

### Key Highlights
- **Symbolic Bug Replay:** Zero-evaluation AST parser + 5 algebra misconception families with `1.48 ms` median CPU latency.
- **Bayesian Selective Policy:** Chooses `TEACH` when confident (`92%` on Turn 1), `PROBE` via expected information gain when rules compete, and `ABSTAIN` on out-of-scope errors (`75.4%` abstention on held-out stress tests).
- **Verified Practice & Reproducibility:** `176` automated `pytest` tests, DVC evaluation pipelines, Docker support, and an explicit Claims → Evidence audit table.
- **Dependency Source of Truth:** `pyproject.toml` / `uv.lock` is the primary environment specification (`requirements.txt` is exported for standard `pip` / Streamlit setups).

---

### Real-World Eedi Benchmark (`n = 4,370` Distractors)
Evaluated unmodified (`finals-freeze-3` AST + Bayesian selective policy) on real student distractors from the [Eedi Mining Misconceptions in Mathematics](https://kaggle.com) dataset (`scripts/eval_eedi.py`, report saved in `reports/eedi_full_report.json`):

| Metric | Result (`n = 4,370`) | Notes |
| :--- | :--- | :--- |
| **Selective `TEACH` Precision** | **`100.0%` (`6 / 6`)** | Zero false diagnoses when BugLens commits to teaching |
| **Out-of-Scope Abstention Rate** | **`100.0%` (`4,031 / 4,031`)** | Zero hallucinations on unmodeled Eedi topics |
| **In-Scope `TEACH` Coverage** | `1.77%` (`6 / 339` total; `6 / 195` expression-level) | Strict AST gate abstains on multi-step/UK-curriculum variants outside the 5 prototype rules |

---

﻿# BugLens

Neuro-symbolic math tutor for Grades 6–8 (Techfest IIT Bombay · Perceptron, Problem 8).

## 60-Second Offline Quickstart

```bash
python -m streamlit run app/streamlit_app.py --server.port 8501
```

Or `make demo` / `./run_demo.sh`. No API keys required.

## Architecture

```text
Attempt -> Normalize (\(\frac ->\) a/b) -> Symbolic replay (5 families)
        -> Diagnosis + posterior   -> Policy (TEACH / PROBE / ABSTAIN)
        -> Targeted lesson / follow-up + BKT cross-session state
```

## Claims -> Evidence

| Claim | Status | Backing artifact / note |
| --- | --- | --- |
| 5-family symbolic replay + diagnosis | Implemented | `src/buglens/pedagogy/`, `app/demo_flow.py`, `app/posterior_view.py` |
| Policy metrics (`tau_teach=0.55`, precision, coverage) | Held-out synthetic templates | `reports/metrics.json` |
| Simulated learner study | Synthetic / simulated | `reports/simulation_summary.json`, `reports/simulation_config.json` |
| CPU latency (`p50=1.482 ms`, `p95=2.235 ms`) | Measured on dev laptop | `docs/audit.md` (replay + adapter only; no live DeBERTa) |
| Cross-session BKT states | Implemented | `app/multisession_view.py` (5-session chart is illustrative) |
| Eedi transfer test | Not completed | Marked `not completed` in `app/evidence_view.py` and `docs/limitations.md` |
| ~150-item gold set + Cohen's kappa | Not completed | Marked `not completed` in `app/evidence_view.py` and `docs/limitations.md` |
