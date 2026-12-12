from __future__ import annotations

import json
import random
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from buglens.pedagogy.diagnostic_adapter import diagnose
from buglens.pedagogy.live_replay import replay_attempt

SEED = 7
N_PER_FAMILY = 70
FAMILIES = (
    "fraction_add",
    "binomial_expand",
    "operator_precedence",
    "unary_minus_distrib",
    "transposition_sign",
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _heldout_case(fam: str, rng: random.Random) -> tuple[str, str]:
    if fam == "fraction_add":
        a, c = rng.randint(2, 9), rng.randint(2, 9)
        b, d = rng.choice([5, 7, 8, 9, 11]), rng.choice([6, 8, 9, 10, 13])
        return f"{a}/{b} + {c}/{d}", f"{a + c}/{b + d}"
    if fam == "binomial_expand":
        v = rng.choice(["m", "p", "t", "y"])
        k = rng.randint(3, 9)
        return f"({v} + {k})^2", f"{v}^2 + {k * k}"
    if fam == "operator_precedence":
        a, b, c = rng.randint(3, 12), rng.randint(2, 9), rng.randint(2, 7)
        return f"{a} + {b} * {c}", str((a + b) * c)
    if fam == "unary_minus_distrib":
        a, b, c = rng.randint(8, 19), rng.randint(2, 7), rng.randint(2, 8)
        return f"{a} - ({b} + {c})", str(a - b + c)
    k, b, c = rng.randint(2, 6), rng.randint(3, 11), rng.randint(12, 29)
    return f"{k}*x + {b} = {c}", f"{k}*x = {c + b}"


def _ceiling_case(fam: str, rng: random.Random) -> tuple[str, str]:
    if fam == "fraction_add":
        a, b = rng.randint(1, 4), rng.randint(3, 6)
        c, d = rng.randint(1, 4), rng.randint(3, 6)
        return f"{a}/{b} + {c}/{d}", f"{a + c}/{b + d}"
    if fam == "binomial_expand":
        k = rng.randint(1, 5)
        return f"(x + {k})^2", f"x^2 + {k * k}"
    if fam == "operator_precedence":
        a, b, c = rng.randint(1, 6), rng.randint(2, 5), rng.randint(2, 4)
        return f"{a} + {b} * {c}", str((a + b) * c)
    if fam == "unary_minus_distrib":
        a, b, c = rng.randint(6, 12), rng.randint(1, 4), rng.randint(1, 4)
        return f"{a} - ({b} + {c})", str(a - b + c)
    b, c = rng.randint(1, 6), rng.randint(7, 15)
    return f"x + {b} = {c}", f"x = {c + b}"


def _perturb(attempt: str, rng: random.Random) -> tuple[str, str]:
    r = rng.random()
    if r < 0.18:
        if "/" in attempt:
            num, den = attempt.split("/", 1)
            f = Fraction(int(num) + rng.choice([-1, 1]), max(2, int(den)))
            return f"{f.numerator}/{f.denominator}", "random_slip"
        return f"{attempt} + {rng.randint(1, 3)}", "random_slip"
    if r < 0.34:
        return attempt.replace(" ", ""), "answer_decay"
    if r < 0.50:
        return f"{attempt} + 1", "bug_plus_slip"
    return attempt, "clean_heldout"


def _predict(q: str, ans: str) -> tuple[str | None, float, bool]:
    reps, bank, _ = replay_attempt(q, ans)
    if not reps:
        return None, 0.0, True
    res = diagnose(reps, bank)
    dec = res.decision
    post = dict(getattr(dec, "posterior", {}) or {})
    top = getattr(dec, "top_bug_id", None) or (max(post, key=post.get) if post else None)
    conf = float(post.get(top, 0.0)) if top else 0.0
    abstained = getattr(dec, "action", "ABSTAIN") == "ABSTAIN" or top is None
    return top, conf, abstained


def _score(rows: list[dict]) -> dict[str, float]:
    n = len(rows)
    top1 = sum(1 for r in rows if r["pred"] == r["gold"]) / n
    abstain = sum(1 for r in rows if r["abstained"]) / n

    f1s = []
    for fam in FAMILIES:
        tp = sum(1 for r in rows if r["pred"] == fam and r["gold"] == fam)
        fp = sum(1 for r in rows if r["pred"] == fam and r["gold"] != fam)
        fn = sum(1 for r in rows if r["pred"] != fam and r["gold"] == fam)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    macro_f1 = sum(f1s) / len(f1s)

    bins: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        b = min(9, int(max(0.0, min(0.9999, r["conf"])) * 10))
        bins[b].append(r)
    ece = sum(
        (len(bucket) / n)
        * abs(
            (sum(1 for r in bucket if r["pred"] == r["gold"]) / len(bucket))
            - (sum(r["conf"] for r in bucket) / len(bucket))
        )
        for bucket in bins.values()
    )
    return {
        "top1_accuracy": round(top1, 4),
        "macro_f1": round(macro_f1, 4),
        "ece_10bin": round(ece, 4),
        "abstention_rate": round(abstain, 4),
    }


def _bootstrap_ci(rows: list[dict], seed: int, b_iters: int = 500) -> dict[str, list[float]]:
    rng = random.Random(seed)
    n = len(rows)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(b_iters):
        draw = [rows[rng.randrange(n)] for _ in range(n)]
        m = _score(draw)
        for k, v in m.items():
            samples[k].append(v)
    cis: dict[str, list[float]] = {}
    for k, vals in samples.items():
        vals.sort()
        cis[k] = [vals[int(0.025 * (b_iters - 1))], vals[int(0.975 * (b_iters - 1))]]
    return cis


def _eval_split(mode: str, seed: int) -> dict:
    rng = random.Random(seed)
    rows = []
    perturb_counts: dict[str, int] = defaultdict(int)
    confusion: dict[str, dict[str, int]] = {fam: defaultdict(int) for fam in FAMILIES}
    for fam in FAMILIES:
        for _ in range(N_PER_FAMILY):
            if mode == "stress":
                q, base_ans = _heldout_case(fam, rng)
                ans, kind = _perturb(base_ans, rng)
            else:
                q, ans = _ceiling_case(fam, rng)
                kind = "in_distribution"
            pred, conf, abstained = _predict(q, ans)
            perturb_counts[kind] += 1
            confusion[fam][pred or "ABSTAIN"] += 1
            rows.append(
                {
                    "gold": fam,
                    "pred": pred,
                    "conf": conf,
                    "abstained": abstained,
                    "perturbation": kind,
                }
            )
    return {
        "metrics": _score(rows),
        "ci_95": _bootstrap_ci(rows, seed + 101),
        "perturbations": dict(perturb_counts),
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }


def main() -> None:
    stress = _eval_split("stress", SEED)
    ceiling = _eval_split("ceiling", SEED + 1)
    payload = {
        "seed": SEED,
        "n": N_PER_FAMILY * len(FAMILIES),
        "git_commit": _git_commit(),
        "provenance": "Held-out synthetic templates (non-circular)",
        "stress": stress,
        "ceiling": {
            "label": "Ceiling (in-distribution, synthetic)",
            **ceiling,
        },
    }
    out = Path("reports/stress_test.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("STRESS_TEST_OK", payload["n"], stress["metrics"], ceiling["metrics"])


if __name__ == "__main__":
    main()
