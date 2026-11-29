from buglens.symbolic.sampler import (
    generate_verified_candidates
)

from buglens.symbolic.llm_context import (
    create_isolated_contexts,
    validate_student_context
)


print("LLM CONTEXT ISOLATION TESTING\n")


# Generate test candidate
candidates = generate_verified_candidates(
    target_count=5,
    seed=2026
)

passed = 0

if not candidates:

    raise RuntimeError("No verified candidates generated")


for candidate in candidates:

    student_messages, evaluator = (
        create_isolated_contexts(candidate)
    )

    # Test 1: Student context validation
    if validate_student_context(student_messages):

        print("PASS: Student context structure")
        passed += 1

    else:

        print("FAIL: Student context structure")

    # Test 2: Correct answer available internally
    if evaluator.correct_answer == candidate.correct_answer:

        print("PASS: Evaluator has correct answer")
        passed += 1

    else:

        print("FAIL: Evaluator answer missing")

    # Test 3: Bug IDs remain internal
    student_text = " ".join(
        message["content"]
        for message in student_messages
    )

    hidden_ids = [
        "B1_FRAC_ADD",
        "B2_BINOM_SQ",
        "B3_NO_PREC",
        "B4_NEG_BRACKET",
        "B5_TRANSP_SIGN"
    ]

    if not any(
        bug_id in student_text
        for bug_id in hidden_ids
    ):

        print("PASS: Hidden Bug IDs not exposed")
        passed += 1

    else:

        print("FAIL: Bug ID leaked")


print("\nTesting Complete!")
print("Total Checks:", passed)
print("Expected Checks:", len(candidates) * 3)