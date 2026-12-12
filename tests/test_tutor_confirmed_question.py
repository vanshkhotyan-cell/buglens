from __future__ import annotations

from buglens.pedagogy.diagnostic_adapter import diagnose
from buglens.pedagogy.live_replay import replay_attempt


def _top_bug(dec) -> str | None:
    if dec is None:
        return None
    post = dict(getattr(dec, "posterior", {}) or {})
    return max(post, key=post.get) if post else None


def test_confirmed_question_2_3_plus_1_4_detects_fraction_add() -> None:
    reps, bank, _ = replay_attempt("2/3 + 1/4", "3/7")
    assert reps
    dec = diagnose(reps, bank).decision
    assert dec.action == "TEACH"
    assert _top_bug(dec) == "fraction_add"

    wrong_reps, wrong_bank, _ = replay_attempt("1/2 + 4/3", "3/7")
    wrong_dec = diagnose(wrong_reps, wrong_bank).decision if wrong_reps else None
    assert _top_bug(wrong_dec) != "fraction_add"
