from buglens.symbolic.verifier import verify_candidate
from buglens.schemas import BugID


test_cases = [
    (
        r"\frac{1}{2}+\frac{1}{3}",
        BugID.B1_FRAC_ADD,
        "5/6",
        "2/5"
    ),
    (
        "(2+3)^2",
        BugID.B2_BINOM_SQ,
        "25",
        "13"
    ),
    (
        "2+3*4",
        BugID.B3_NO_PREC,
        "14",
        "20"
    ),
    (
        "10-(4-1)",
        BugID.B4_NEG_BRACKET,
        "7",
        "5"
    ),
    (
        "x+3=7",
        BugID.B5_TRANSP_SIGN,
        "4",
        "10"
    )
]


passed = 0

print("VERIFIED CANDIDATE TESTING\n")

for expression, bug_id, correct, faulty in test_cases:

    result = verify_candidate(expression)

    if result is None:
        print("FAIL:", expression)
        print("Candidate rejected unexpectedly")
        continue

    bug_results = dict(result.bug_answers)

    success = (
        result.correct_answer == correct
        and bug_results.get(bug_id) == faulty
        and bug_id in result.applicable_families
    )

    if success:
        print("PASS:", expression)
        print("Correct:", result.correct_answer)
        print("Faulty:", bug_results[bug_id])
        passed += 1

    else:
        print("FAIL:", expression)
        print("Actual:", result)


# Unsupported expression test

result = verify_candidate("x+5")

if result is None:
    print("\nPASS: Unsupported candidate rejected")
    passed += 1
else:
    print("\nFAIL: Unsupported candidate accepted")


print(f"\nTotal Passed: {passed}/6")
print("Testing Complete!")