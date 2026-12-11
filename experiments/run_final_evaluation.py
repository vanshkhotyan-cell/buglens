"""Run from the repository root with python -m experiments.run_final_evaluation."""

from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
from random import Random
import subprocess

from experiments.final_generator import evaluate
from experiments.final_simulation import SCENARIOS, study
from experiments.pilot_analysis import analyze
from experiments.sim_learners import Memory, Population
import matplotlib
import pandas as pd

from buglens.final_evidence import FILES, SOURCES, digest
from buglens.pedagogy.adaptive_policy import IDS, band_for, recent_recurrences, recommend
from buglens.pedagogy.bkt_tracer import Parameters
from buglens.pedagogy.practice_provider import select_item
from buglens.pedagogy.remediation import FAMILIES
from buglens.pedagogy.review_queue import review_queue

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final_evaluation"
CONFIG = {
    "schema": 1,
    "requests_per_cell": 100,
    "generator_seed": 8100,
    "seeds": [17, 41],
    "cohort": 24,
    "sessions": 5,
    "budget": 3,
    "draws": 1000,
    "bootstrap_seed": 504,
    "scenarios": SCENARIOS,
}


def policy_cases():
    rows = []

    def check(name, actual, expected):
        rows.append(
            {
                "scenario": name,
                "actual": str(actual),
                "expected": str(expected),
                "passed": actual == expected,
            }
        )

    f = IDS[0]
    db = Memory(Parameters())
    learner = db.create_learner()
    db.start_session(learner, "s")

    def events():
        return db.history(learner)

    def choice(**kwargs):
        return recommend(events(), db.prior(learner).active, **kwargs)

    check("cold start", choice().family, f)
    check("skipped delivery rotates", choice(served=[f]).family, IDS[1])
    check("skip is neutral", len(events()), 0)
    check("outstanding probe", choice(pending_probe=True).activity, "probe")
    db.observe(learner, "s", f, "diag", "bug")
    db.observe(learner, "s", f, "0", "correct", kind="practice", completed=True)
    db.start_session(learner, "t")
    check("modeled relapse", round(db.prior(learner).active[f], 4), 0.3825)
    check("relapse alone is not recurrence", bool(recent_recurrences(events())), False)
    due = [r.family for r in review_queue(db, learner, "t", now=db.now)]
    check("review before probe", choice(due=due, pending_probe=True).activity, "review")
    for i in range(2):
        db.observe(learner, "t", f, str(i + 1), "correct", kind="practice")
    check("cross-session promotion", band_for(events(), f), "intermediate")
    check("delayed promotion sensitivity", band_for(events(), f, promote=4), "foundation")
    db.observe(learner, "t", f, "unknown", "other", kind="practice")
    check("unclassified neutral", band_for(events(), f), "intermediate")
    for i in range(2):
        db.observe(learner, "t", f, "bug" + str(i), "bug", kind="practice")
    check("reinforcement", choice().family, f)
    check("demotion", band_for(events(), f), "foundation")
    check("observed recurrence", f in recent_recurrences(events()), True)
    served = []
    for _ in range(40):
        served.insert(0, choice(served=served).family)
    check(
        "rotation coverage in every 13 deliveries",
        min(len(set(served[i : i + 13])) for i in range(28)),
        5,
    )
    empty = select_item(
        FAMILIES[0], set(), Random(0), sampler=lambda *_: None, authored_fallback=False
    )
    check("exhausted request", empty.item, None)
    db.db.close()
    return pd.DataFrame(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def report_text(summary, sensitivity):
    lines = [
        "# Final engineering evaluation",
        "",
        f"Configuration v1. {summary['requests']} seeded requests across 30 cells.",
        "",
        "## Generator results",
        "",
    ]
    for mode, row in summary["generator"].items():
        lines.append(
            f"- {mode}: {row['issued']}/{row['requests']} issued; {row['unavailable']} unavailable; {row['unique']} distinct within-cell fingerprints summed."
        )
    lines += [
        "",
        f"Policy checks passed: {summary['checks_passed']}/{summary['checks']}.",
        "",
        "## Matched synthetic normalized gain differences",
        "",
        "| Scenario | Adaptive minus | Difference | Paired 95% interval |",
        "|---|---|---:|---|",
    ]
    for r in sensitivity.query("metric == 'gain_mean'").itertuples():
        lines.append(
            f"| {r.scenario} | {r.comparison.split(' - ')[1]} | {r.difference:.3f} | [{r.lo:.3f}, {r.hi:.3f}] |"
        )
    lines += [
        "",
        "Difficulty has no response or learning effect in the simulator. Equal adaptive and fixed results follow from that assumption.",
        "The simulation measures synthetic trajectories only. No human outcomes or new held-out diagnostic scores were measured.",
        "The generator CSV includes rejection counts, classification checks, diversity and wall-clock latency for every band.",
    ]
    return "\n".join(lines) + "\n"


def run():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if OUT == ROOT / "reports/final_evaluation" and (OUT / "config.json").exists():
        saved = json.loads((OUT / "config.json").read_text())
        # Historical evidence must be regenerated with its original provider.
        provider = "buglens/pedagogy/practice_provider.py"
        if saved["source_hashes"][provider] != digest(ROOT / provider):
            raise SystemExit(
                "Preserved Phase 11 evidence. Use python -m experiments.final_acceptance for the current provider."
            )
    OUT.mkdir(exist_ok=True)
    config = dict(
        CONFIG,
        population_defaults=asdict(Population()),
        tutor=asdict(Parameters()),
        source_hashes={p: digest(ROOT / p) for p in SOURCES},
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        working_tree=subprocess.check_output(
            ["git", "status", "--short", "--untracked-files=normal"], cwd=ROOT, text=True
        ).splitlines(),
        python=platform.python_version(),
        platform=platform.platform(),
        dependencies={
            p: version(p) for p in ("numpy", "sympy", "pandas", "matplotlib", "streamlit")
        },
        lock_sha256=digest(ROOT / "uv.lock"),
    )
    write_json(OUT / "config.json", config)
    gen = evaluate(CONFIG["requests_per_cell"], CONFIG["generator_seed"])
    policy = policy_cases()
    sim, sensitivity = study(CONFIG)
    for name, frame in (
        ("generator", gen),
        ("policy", policy),
        ("simulation", sim),
        ("sensitivity", sensitivity),
    ):
        frame.to_csv(OUT / (name + ".csv"), index=False)
    summary = {
        "requests": int(gen.requests.sum()),
        "generator": gen.drop(columns="mean_ms")
        .groupby("mode")
        .sum(numeric_only=True)
        .to_dict("index"),
        "checks_passed": int(policy.passed.sum()),
        "checks": len(policy),
        "synthetic_pilot": analyze(
            pd.read_csv(ROOT / "experiments/fixtures/synthetic_paired_scores.csv")
        ),
    }
    write_json(OUT / "summary.json", summary)
    (OUT / "report.md").write_text(report_text(summary, sensitivity))
    ax = (
        gen.query("mode=='strict'")
        .pivot(index="family", columns="band", values="unique")
        .plot.bar(rot=20)
    )
    ax.set_ylabel("Distinct fingerprints in 100 requests")
    plt.tight_layout()
    plt.savefig(OUT / "diversity.png")
    plt.close()
    ax = sim.pivot(index="scenario", columns="arm", values="gain_mean").plot.bar(rot=30)
    ax.set_ylabel("Mean normalized gain (synthetic)")
    plt.tight_layout()
    plt.savefig(OUT / "synthetic_gain.png")
    plt.close()
    write_json(OUT / "manifest.json", {name: digest(OUT / name) for name in FILES})


if __name__ == "__main__":
    run()

import matplotlib as _mpl

_mpl.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#0f172a",
        "savefig.facecolor": "#0f172a",
        "text.color": "#e2e8f0",
        "axes.labelcolor": "#e2e8f0",
        "axes.edgecolor": "#475569",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "legend.facecolor": "#1e293b",
        "legend.edgecolor": "#475569",
    }
)
