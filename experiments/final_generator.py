"""Exercise the production band-specific selection path and independently check issued items."""

from collections import deque
from random import Random
from time import perf_counter

import pandas as pd

from buglens.pedagogy.adaptive_policy import BANDS
from buglens.pedagogy.practice_provider import band_sampler, select_item
from buglens.pedagogy.question_identity import HISTORY_WINDOW
from buglens.pedagogy.remediation import FAMILIES
from buglens.pedagogy.review_queue import classify
from buglens.symbolic.operators import run_all_operators
from buglens.symbolic.parser import parse


def evaluate(requests, seed):
    rows = []
    for i, family in enumerate(FAMILIES):
        for j, band in enumerate(BANDS):
            for mode in ("rolling", "strict"):
                rng = Random(seed + 3 * i + j)
                seen = set()
                recent = deque(maxlen=HISTORY_WINDOW)
                invalid = duplicates = issued = correct = target = rivals = fallback = 0
                seconds = 0.0
                for _ in range(requests):
                    start = perf_counter()
                    result = select_item(
                        family,
                        recent if mode == "rolling" else seen,
                        rng,
                        sampler=band_sampler(band),
                        authored_fallback=False,
                    )
                    seconds += perf_counter() - start
                    invalid += result.rejected
                    duplicates += result.duplicates
                    if result.item is None:
                        continue
                    item = result.item
                    issued += 1
                    fallback += int("fallback" in item.source)
                    seen.add(item.fingerprint)
                    recent.append(item.fingerprint)
                    ex = item.example
                    correct += classify(ex, str(ex.value)) == "correct"
                    target += classify(ex, str(ex.wrong_value)) == "bug"
                    rivals += not any(
                        r.applicable and r.bug_id != family.replay_id
                        for r in run_all_operators(parse(ex.question))
                    )
                rows.append(
                    {
                        "family": family.replay_id,
                        "band": band,
                        "mode": mode,
                        "requests": requests,
                        "issued": issued,
                        "unique": len(seen),
                        "invalid": invalid,
                        "duplicates": duplicates,
                        "correct": correct,
                        "target": target,
                        "rivals_excluded": rivals,
                        "fallback": fallback,
                        "unavailable": requests - issued,
                        "mean_ms": 1000 * seconds / requests,
                    }
                )
    return pd.DataFrame(rows)
