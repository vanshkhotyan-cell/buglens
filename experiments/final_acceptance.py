"""Re-run the original generator workload and measure synthetic application operations."""

from importlib.metadata import version
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter

from experiments.final_generator import evaluate
import pandas as pd
from streamlit.testing.v1 import AppTest

from buglens.final_evidence import digest, load_bundle
from buglens.pedagogy.adaptive_policy import band_for
from buglens.pedagogy.bkt_tracer import MisconceptionTracer
from buglens.pedagogy.learner_progress import family_summary
from buglens.pedagogy.practice_provider import band_sampler, verify
from buglens.pedagogy.remediation import FAMILIES
from buglens.pedagogy.review_queue import review_queue

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final_acceptance"


def timed(fn):
    samples = []
    for _ in range(5):
        start = perf_counter()
        fn()
        samples.append(1000 * (perf_counter() - start))
    return median(samples)


def run():
    baseline = ROOT / "reports/final_evaluation"
    cfg, _ = load_bundle(baseline)
    data = evaluate(cfg["requests_per_cell"], cfg["generator_seed"])
    previous = pd.read_csv(baseline / "generator.csv")
    comparison = previous.merge(
        data, on=["family", "band", "mode"], suffixes=("_before", "_after"), validate="one_to_one"
    )
    OUT.mkdir(exist_ok=True)
    comparison.to_csv(OUT / "generator_comparison.csv", index=False)
    tracer = MisconceptionTracer(None)
    learner = tracer.create_learner()
    tracer.start_session(learner, "audit")
    rows = []
    count = 0
    for size in (100, 1000, 5000):
        while count < size:
            tracer.observe(
                learner,
                "audit",
                FAMILIES[count % 5].replay_id,
                str(count),
                "correct" if count % 3 else "bug",
                kind="practice",
            )
            count += 1
        events = tracer.history(learner)
        rows.append(
            {
                "events": size,
                "history_read_ms": timed(lambda: tracer.history(learner)),
                "band_replay_ms": timed(
                    lambda events=events: band_for(events, FAMILIES[0].replay_id)
                ),
                "dashboard_summary_ms": timed(lambda events=events: family_summary(events)),
                "review_queue_ms": timed(lambda: review_queue(tracer, learner, "audit")),
            }
        )

    def startup():
        app = AppTest.from_file(str(ROOT / "app/streamlit_app.py")).run()
        if app.exception:
            raise RuntimeError("Startup failed")

    rng = Random(21)
    raw = band_sampler("advanced")(FAMILIES[1], rng)
    metadata = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "streamlit": version("streamlit"),
        "timing": "median of five in-process calls; AppTest startup includes first page render",
        "startup_ms": timed(startup),
        "scaled_square_verify_ms": timed(lambda: verify(FAMILIES[1], raw)),
        "profile_timings": rows,
        "generator_seed": cfg["generator_seed"],
        "requests_per_cell": cfg["requests_per_cell"],
        "baseline_sha256": digest(baseline / "generator.csv"),
        "comparison_sha256": digest(OUT / "generator_comparison.csv"),
    }
    (OUT / "benchmark.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    run()
