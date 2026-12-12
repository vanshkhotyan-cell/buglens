from __future__ import annotations

import re

from buglens.pedagogy.diagnostic_adapter import diagnose
from buglens.pedagogy.live_replay import replay_attempt


def _top_bug(dec) -> str | None:
    if dec is None:
        return None
    post = dict(getattr(dec, "posterior", {}) or {})
    return max(post, key=post.get) if post else None


def _resolve_confirmed_expr(sub: dict) -> str:
    sub_q = str(sub.get("question") or "").strip()
    sub_latex = str(sub.get("latex") or "").strip()
    raw = (
        sub.get("confirmed_question")
        or (sub_latex if sub_q.endswith(".") and sub_latex else sub_q)
        or sub_latex
    )
    return re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", raw).strip()


def test_confirmed_question_2_3_plus_1_4_detects_fraction_add() -> None:
    sub = {
        "question": "Add the fractions.",
        "latex": r"\frac{2}{3} + \frac{1}{4}",
        "attempt": "3/7",
    }
    expr = _resolve_confirmed_expr(sub)
    assert expr == "2/3 + 1/4"

    reps, bank, _ = replay_attempt(expr, sub["attempt"])
    assert reps
    dec = diagnose(reps, bank).decision
    assert dec.action == "TEACH"
    assert _top_bug(dec) == "fraction_add"

    wrong_reps, wrong_bank, _ = replay_attempt("1/2 + 4/3", "3/7")
    wrong_dec = diagnose(wrong_reps, wrong_bank).decision if wrong_reps else None
    assert _top_bug(wrong_dec) != "fraction_add"
