from buglens.symbolic.verifier import are_equivalent
from buglens.schemas import EquivalenceStatus


test_cases = [
    (
        "(x+1)^2",
        "x^2+2*x+1",
        EquivalenceStatus.EQUIVALENT
    ),
    (
        r"\frac{1}{2}+\frac{1}{3}",
        "5/6",
        EquivalenceStatus.EQUIVALENT
    ),
    (
        "x+1",
        "x+2",
        EquivalenceStatus.NOT_EQUIVALENT
    ),
    (
        "x+3=7",
        "x=4",
        EquivalenceStatus.EQUIVALENT
    ),
    (
        "x+3=7",
        "x=5",
        EquivalenceStatus.NOT_EQUIVALENT
    )
]


passed = 0

print("SYMPY VERIFIER TESTING\n")

if __name__ == "__main__":

    for expr1, expr2, expected in test_cases:

        result = are_equivalent(expr1, expr2)

        if result.status == expected:

            print("PASS:", expr1, "vs", expr2)
            print("Status:", result.status.value)
            print("Tier:", result.tier_used)
            passed += 1

        else:

            print("FAIL:", expr1, "vs", expr2)
            print("Expected:", expected.value)
            print("Actual:", result)

    print(f"\nTotal Passed: {passed}/5")
    print("Testing Complete!")