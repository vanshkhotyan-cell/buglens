from __future__ import annotations

from dataclasses import dataclass

from buglens.pedagogy.diagnostic_adapter import diagnose
from buglens.pedagogy.live_replay import replay_attempt

DEMO_SEED = 7


@dataclass(frozen=True)
class PresetAttempt:
    key: str
    label: str
    question: str
    latex: str
    attempt: str
    intent: str


MANUAL_PRESETS: tuple[PresetAttempt, ...] = (
    PresetAttempt(
        key="frac_3_7",
        label="fraction bug 3/7",
        question="2/3 + 1/4",
        latex=r"\frac{2}{3} + \frac{1}{4}",
        attempt="3/7",
        intent="TEACH (fraction_add)",
    ),
    PresetAttempt(
        key="binom_sq",
        label="binomial bug a²+b²",
        question="(a + b)^2",
        latex=r"(a + b)^2",
        attempt="a^2 + b^2",
        intent="TEACH (binomial_expand)",
    ),
    PresetAttempt(
        key="ambig",
        label="ambiguous",
        question="2 + 3*0 - (1 - 1)",
        latex=r"2 + 3\times 0 - (1 - 1)",
        attempt="0",
        intent="PROBE (operator_precedence vs unary_minus_distrib)",
    ),
    PresetAttempt(
        key="slip",
        label="slip",
        question="2/3 + 1/4",
        latex=r"\frac{2}{3} + \frac{1}{4}",
        attempt="10/12",
        intent="SLIP / ABSTAIN",
    ),
)

DEMO_TURNS: tuple[PresetAttempt, ...] = (
    MANUAL_PRESETS[0],
    MANUAL_PRESETS[2],
    MANUAL_PRESETS[3],
)


def run_attempt_payload(item: PresetAttempt) -> dict:
    if item.key == "ambig":
        from buglens.pedagogy.diagnostic_fixtures import CASES

        *_, reps, bank = CASES["Ambiguous working"]
        msg = "Ambiguous fixture: two rules match 0."
    else:
        reps, bank, msg = replay_attempt(item.question, item.attempt)
    result = diagnose(reps, bank) if reps else None
    return {
        "submission": {
            "id": f"demo-{item.key}",
            "question": item.question,
            "latex": item.latex,
            "attempt": item.attempt,
        },
        "replay_outputs": reps,
        "probe_bank": bank,
        "replay_message": msg,
        "diagnosis": result.decision if result else None,
        "diagnosis_result": result,
        "intent": item.intent,
    }


def run_scripted_demo(seed: int = DEMO_SEED) -> list[dict]:
    return [
        {"turn": idx, "seed": seed, "preset": item, **run_attempt_payload(item)}
        for idx, item in enumerate(DEMO_TURNS, 1)
    ]


def resolve_ambig_probe(bug_answer: bool = True) -> dict:
    """Apply one BinaryProbe observation via Bayes' rule using probe.match_likelihood."""
    from buglens.pedagogy.diagnostic_fixtures import CASES

    *_, reps, bank = CASES["Ambiguous working"]
    base = diagnose(reps, bank)
    probe = next((b for b in bank if b.template_id == "brackets"), bank[0])
    prior = dict(base.decision.posterior)
    ml = probe.match_likelihood
    unnorm = {}
    for idx, (hyp, p_h) in enumerate(prior.items()):
        if isinstance(ml, dict):
            lk_bug = float(ml.get(hyp, 0.5))
        else:
            lk_bug = float(ml[idx]) if idx < len(ml) else 0.5
        lk = lk_bug if bug_answer else (1.0 - lk_bug)
        unnorm[hyp] = p_h * lk
    z = sum(unnorm.values()) or 1.0
    post = {h: v / z for h, v in unnorm.items()}
    top = max(post, key=post.get)
    tau = float(getattr(base.decision, "threshold", 0.55))
    return {
        "probe": probe,
        "bug_answer": bug_answer,
        "posterior": post,
        "top_bug_id": top,
        "action": "TEACH" if post[top] >= tau else "PROBE",
        "normalizing_constant": z,
    }
