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
        question="2x + 4 = 10",
        latex=r"2x + 4 = 10",
        attempt="2x = 14",
        intent="ABSTAIN (unmatched linear step)",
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
