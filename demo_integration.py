import numpy as np

from buglens.symbolic.replay import replay_all_bugs
from buglens.modeling.fusion import (
    ALL_CLASSES,
    smoothed_symbolic_likelihood,
    log_linear_pool,
)
from buglens.symbolic.sampler import generate_verified_candidates
from buglens.symbolic.scorer import select_max_eig


def main():

    print("\n========== BUGLENS DEMO ==========\n")

    # STEP 1: Student input
    question = "2-(6-x)=2"
    student_answer = "-6"
    correct_answer = "6"

    print("Question:", question)
    print("Student Answer:", student_answer)
    print("Correct Answer:", correct_answer)

    # STEP 2: Run mathematical bug operators
    replay = replay_all_bugs(
        question,
        student_answer,
        correct_answer,
    )

    print("\n--- BUG REPLAY ---")

    for result in replay:
        if result.applicable:
            print(
                result.bug_id,
                "| Predicted:", result.predicted_expression,
                "| Match:", result.matches_student,
            )

    # STEP 3: Calculate symbolic likelihood
    symbolic_probs = smoothed_symbolic_likelihood(
        list(replay)
    )

    # STEP 4: Calculate fusion posterior
    prior = np.full(len(ALL_CLASSES), 1 / len(ALL_CLASSES))

    posterior = log_linear_pool(
        prior,
        symbolic_probs,
        p_nn=None,
        alphas=(0.1, 1.0, 0.0),
    )

    print("\n--- BUG PROBABILITIES ---")

    for name, probability in zip(ALL_CLASSES, posterior):
        print(f"{name}: {probability:.4f}")

    detected_bug = ALL_CLASSES[int(np.argmax(posterior[:5]))]

    print("\nDetected Bug:", detected_bug)

    # STEP 5: Generate verified questions
    candidates = generate_verified_candidates(
        target_count=40,
        seed=2026,
        max_attempts=1200,
    )

    print("\nGenerated Questions:", len(candidates))

    # STEP 6: Select maximum EIG question
    # Uses scorer's independent default prior.
    best = select_max_eig(candidates)

    if best:
        print("\n--- NEXT QUESTION ---")
        print("Question:", best.candidate.question)
        print("Correct Answer:", best.candidate.correct_answer)
        print("EIG:", round(best.eig_bits, 5))

    print("\n========== DEMO COMPLETE ==========\n")


if __name__ == "__main__":
    main()