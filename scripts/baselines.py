from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from buglens.pedagogy.live_replay import replay_attempt  # noqa: E402
from stress_test import (  # noqa: E402
    FAMILIES,
    N_PER_FAMILY,
    SEED,
    _bootstrap_ci,
    _heldout_case,
    _perturb,
    _predict,
    _score,
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _build_split() -> list[dict[str, str]]:
    rng = random.Random(SEED)
    items: list[dict[str, str]] = []
    for fam in FAMILIES:
        for _ in range(N_PER_FAMILY):
            q, base_ans = _heldout_case(fam, rng)
            ans, kind = _perturb(base_ans, rng)
            items.append({"gold": fam, "q": q, "ans": ans, "perturbation": kind})
    return items


def _replay_only_predict(q: str, ans: str) -> tuple[str | None, float, bool]:
    reps, _, _ = replay_attempt(q, ans)
    matched = [r for r in (reps or []) if getattr(r, "matches_student", False)]
    if not matched:
        return None, 0.0, True
    raw = str(
        getattr(matched[0], "bug_id", None) or getattr(matched[0], "family", None) or ""
    ).lower()
    pred = next((f for f in FAMILIES if f in raw), None)
    if pred is None:
        return None, 0.0, True
    return pred, round(1.0 / len(matched), 4), False


def _eval_rows(rows: list[dict], boot_seed: int) -> dict:
    return {
        "metrics": _score(rows),
        "ci_95": _bootstrap_ci(rows, boot_seed),
    }


def _tfidf_logreg(items: list[dict[str, str]]) -> dict:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
    except ImportError:
        return {"status": "not run — scikit-learn unavailable"}

    texts = [f"{it['q']} => {it['ans']}" for it in items]
    labels = [it["gold"] for it in items]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows: list[dict | None] = [None] * len(items)
    for tr_idx, va_idx in skf.split(texts, labels):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        x_tr = vec.fit_transform([texts[i] for i in tr_idx])
        x_va = vec.transform([texts[i] for i in va_idx])
        clf = LogisticRegression(max_iter=1000, random_state=SEED)
        clf.fit(x_tr, [labels[i] for i in tr_idx])
        probs = clf.predict_proba(x_va)
        classes = list(clf.classes_)
        for local_i, global_i in enumerate(va_idx):
            best_j = max(range(len(classes)), key=lambda j: probs[local_i][j])
            rows[global_i] = {
                "gold": labels[global_i],
                "pred": classes[best_j],
                "conf": float(probs[local_i][best_j]),
                "abstained": False,
            }
    return {"status": "ok", "cv": "5-fold stratified", **_eval_rows(rows, SEED + 205)}


def main() -> None:
    items = _build_split()
    rng_rand = random.Random(SEED + 17)

    majority_rows = [
        {"gold": it["gold"], "pred": FAMILIES[0], "conf": 0.2, "abstained": False} for it in items
    ]
    random_rows = [
        {
            "gold": it["gold"],
            "pred": rng_rand.choice(FAMILIES),
            "conf": 0.2,
            "abstained": False,
        }
        for it in items
    ]
    replay_rows = []
    fused_rows = []
    for it in items:
        r_pred, r_conf, r_abs = _replay_only_predict(it["q"], it["ans"])
        replay_rows.append({"gold": it["gold"], "pred": r_pred, "conf": r_conf, "abstained": r_abs})
        f_pred, f_conf, f_abs = _predict(it["q"], it["ans"])
        fused_rows.append({"gold": it["gold"], "pred": f_pred, "conf": f_conf, "abstained": f_abs})

    payload = {
        "seed": SEED,
        "n": len(items),
        "git_commit": _git_commit(),
        "provenance": "Held-out synthetic templates (non-circular)",
        "models": {
            "majority": _eval_rows(majority_rows, SEED + 201),
            "random": _eval_rows(random_rows, SEED + 202),
            "replay_only": _eval_rows(replay_rows, SEED + 203),
            "fused": _eval_rows(fused_rows, SEED + 204),
            "tfidf_logreg": _tfidf_logreg(items),
            "neural_only": {"status": "not run — no neural component in the shipped build"},
        },
        "eig_vs_random_probes": {
            "status": "Not computed",
            "reason": "Single-turn stress split has no multi-turn student state.",
        },
    }
    out = Path("reports/baselines.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "BASELINES_OK",
        {
            k: v["metrics"]["macro_f1"]
            for k, v in payload["models"].items()
            if isinstance(v, dict) and "metrics" in v
        },
    )


if __name__ == "__main__":
    main()
