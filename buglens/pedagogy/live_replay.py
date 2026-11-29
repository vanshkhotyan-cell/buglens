"""Bridge bounded workspace questions to the team's installed symbolic operators."""

from fractions import Fraction
import re

from buglens.pedagogy.diagnostic_fixtures import PROBES
from buglens.pedagogy.remediation import build_lesson
from buglens.pedagogy.review_queue import matches_answer
from buglens.symbolic.operators import evaluate_numeric, run_all_operators
from buglens.symbolic.parser import parse
from buglens.symbolic.scope import scope_gate


def replay_attempt(question, attempt):
    """Return evidence, eligible probe models and a student-facing outcome."""
    lesson = build_lesson(question)
    normalized = question.strip().replace("−", "-").replace("×", "*")
    # One bounded composite shape supports competing numeric replays.
    composite = re.fullmatch(
        r"\s*\d{1,3}\s*\+\s*\d{1,3}\s*\*\s*\d{1,3}\s*-\s*\(\s*\d{1,3}\s*-\s*\d{1,3}\s*\)",
        normalized,
    )
    if not lesson and not composite:
        return [], (), "This question is outside the supported demonstration shapes."
    if lesson and lesson.family.id == "B1_FRAC_ADD":
        normalized = lesson.original.question
    try:
        node = parse(normalized)
    except ValueError:
        return [], (), "The symbolic parser could not verify this question."
    scope = scope_gate(node)
    if not scope.in_scope:
        return [], (), scope.reason
    equation = "=" in question
    value = lesson.original.value if lesson else evaluate_numeric(node)
    correct = matches_answer(value, attempt, equation=equation)
    traces = []
    for replay in run_all_operators(node):
        if not replay.applicable:
            continue
        prediction = replay.predicted_expression
        if re.fullmatch(r"-?\d+(?:/\d+)?", prediction):
            predicted = Fraction(prediction)
            agrees = matches_answer(predicted, attempt, equation=equation)
            coincides = predicted == value
        elif lesson and replay.bug_id == "binomial_expand":
            # The operator renders unsimplified squares; verify the exact authored form.
            expected = lesson.original.wrong.split("=")[0].replace("^2", "^{2}")
            agrees = prediction.replace(" ", "") == expected and matches_answer(
                lesson.original.wrong_value, attempt
            )
            coincides = lesson.original.wrong_value == value
        else:
            agrees = coincides = False
        traces.append(
            replay.model_copy(
                update={
                    "matches_student": bool(agrees and not correct and not coincides),
                    "matches_correct": bool(coincides),
                }
            )
        )
    matches = {r.bug_id for r in traces if r.matches_student}
    probes = tuple(p for p in PROBES if p.family in matches) if len(matches) > 1 else ()
    if correct:
        message = "Your answer matches the verified solution."
    elif matches:
        message = "The replay predicts your submitted answer. The trace shows one possible rule."
    else:
        message = "No verified replay matches this answer. Use a final number, fraction or expanded polynomial."
    return traces, probes, message
