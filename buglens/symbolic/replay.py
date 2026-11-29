from buglens.schemas import EquivalenceStatus, ReplayOutput

from .parser import parse
from .operators import run_all_operators
from .verifier import are_equivalent


def replay_all_bugs(
    question: str,
    student_answer: str,
    correct_answer: str | None = None,
) -> tuple[ReplayOutput, ...]:
    """
    Run all bug operators and compare their predictions
    with the student's answer and the correct answer.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if not student_answer.strip():
        raise ValueError("Student answer cannot be empty")

    ast = parse(question)

    outputs = run_all_operators(ast)

    replay_results = []

    for output in outputs:

        matches_student = False
        matches_correct = False

        if output.applicable and output.predicted_expression is not None:

            student_result = are_equivalent(
                output.predicted_expression,
                student_answer,
            )

            matches_student = (
                student_result.status == EquivalenceStatus.EQUIVALENT
            )

            if correct_answer is not None:

                correct_result = are_equivalent(
                    output.predicted_expression,
                    correct_answer,
                )

                matches_correct = (
                    correct_result.status == EquivalenceStatus.EQUIVALENT
                )

        updated_output = output.model_copy(
            update={
                "matches_student": matches_student,
                "matches_correct": matches_correct,
            }
        )

        replay_results.append(updated_output)

    return tuple(replay_results)