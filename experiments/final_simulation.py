"""Matched synthetic study of family allocation using the deployed recommendation function."""

from datetime import timedelta

from experiments.sim_learners import (
    Memory,
    Population,
    bounds,
    gain,
    individual_rate,
    intervals,
    summarize,
)
import numpy as np
import pandas as pd

from buglens.pedagogy.adaptive_policy import IDS, recommend
from buglens.pedagogy.bkt_tracer import Parameters
from buglens.pedagogy.review_queue import review_queue

ARMS = ("adaptive", "fixed", "random", "control")
SCENARIOS = {
    "baseline": {},
    "lower_initial": {"initial": 0.3},
    "lower_learning": {"learn": 0.16},
    "higher_relapse": {"relapse": 0.12},
    "higher_slip": {"slip": 0.22},
    "higher_accidental": {"accidental_correct": 0.25},
    "noisy_responses": {"slip": 0.22, "accidental_correct": 0.25},
}


def profile(seed, identity, arm, pop, sessions, budget):
    rng = np.random.default_rng(np.random.SeedSequence([seed, identity]))
    active = rng.random(5) < pop.initial
    initial = active.copy()
    learn = individual_rate(pop.learn, pop.concentration, rng)
    relapse = individual_rate(pop.relapse, pop.concentration, rng)
    tests = rng.random((2, 5))
    natural = rng.random((sessions, 5))
    responses, learning = rng.random((2, sessions, budget))
    random_topics = rng.integers(5, size=(sessions, budget))

    def assess(draws):
        return draws < np.where(active, pop.accidental_correct, 1 - pop.slip)

    before = assess(tests[0])
    memory = Memory(Parameters())
    learner = memory.create_learner()
    served = []
    counts = dict.fromkeys(("diagnostic", "review", "practice", "above_foundation"), 0)
    resolved = np.zeros(5, dtype=int)
    try:
        for n in range(sessions):
            session = str(n)
            if n:
                active |= natural[n] < relapse
            memory.now += timedelta(days=1)
            memory.start_session(learner, session)
            confirmed = None
            for slot in range(budget if arm != "control" else 0):
                if slot == 0:
                    i, kind = n % 5, "diagnostic"
                elif arm == "random":
                    i, kind = int(random_topics[n, slot]), "practice"
                else:
                    due = review_queue(memory, learner, session, now=memory.now)
                    choice = recommend(
                        memory.history(learner),
                        memory.prior(learner).active,
                        (r.family for r in due),
                        confirmed=confirmed,
                        served=served,
                    )
                    i, kind = IDS.index(choice.family), choice.activity
                    counts["above_foundation"] += arm == "adaptive" and choice.band != "foundation"
                correct = responses[n, slot] < (
                    pop.accidental_correct if active[i] else 1 - pop.slip
                )
                counts[kind] += 1
                if kind == "diagnostic" and not correct:
                    confirmed = IDS[i]
                if kind != "diagnostic":
                    served.insert(0, IDS[i])
                    if learning[n, slot] < learn:
                        active[i] = False
                memory.observe(
                    learner,
                    session,
                    IDS[i],
                    f"{n}-{slot}",
                    "correct" if correct else "bug",
                    kind=kind,
                    completed=kind == "practice" and IDS[i] == confirmed,
                )
            resolved[initial & ~active & (resolved == 0)] = n + 1
    finally:
        memory.db.close()
    after = assess(tests[1])
    times = resolved[initial]
    return dict(
        pre=before.mean(),
        post=after.mean(),
        gain=gain(before.mean(), after.mean()),
        initial=int(initial.sum()),
        active_at_end=int((active & initial).sum()),
        baseline_errors=int((~before).sum()),
        repeated_errors=int((~before & ~after).sum()),
        observed_time=int(np.where(times, times, sessions).sum()),
        censored=int((times == 0).sum()),
        coverage=len(set(served)),
        **counts,
        **{f"resolved_{i}": int((times == i).sum()) for i in range(1, sessions + 1)},
    )


def study(cfg):
    groups, contrasts = [], []
    for scenario, params in cfg["scenarios"].items():
        estimates, boot = {}, {}
        n = cfg["cohort"] * len(cfg["seeds"])
        draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(cfg["draws"], n))
        for arm in ARMS:
            frame = pd.DataFrame(
                [
                    profile(seed, i, arm, Population(**params), cfg["sessions"], cfg["budget"])
                    for seed in cfg["seeds"]
                    for i in range(cfg["cohort"])
                ]
            )
            metrics = summarize(frame, cfg["sessions"])
            metrics.pop("curve")
            groups.append(
                dict(
                    scenario=scenario,
                    arm=arm,
                    coverage_mean=frame.coverage.mean(),
                    above_foundation=int(frame.above_foundation.sum()),
                    **metrics,
                )
            )
            estimates[arm] = metrics
            boot[arm] = intervals(frame, draws)
        for arm in ARMS[1:]:
            for metric, vals in boot["adaptive"].items():
                lo, hi = bounds(vals - boot[arm][metric])
                a, b = estimates["adaptive"][metric], estimates[arm][metric]
                contrasts.append(
                    {
                        "scenario": scenario,
                        "comparison": f"adaptive - {arm}",
                        "metric": metric,
                        "difference": a - b if a is not None and b is not None else None,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(groups), pd.DataFrame(contrasts)
