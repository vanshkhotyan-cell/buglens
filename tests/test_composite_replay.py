from buglens.symbolic.parser import parse
from buglens.symbolic.operators import apply_composite_b1_b3

from buglens.schemas import (
    BugID,
    EquivalenceStatus
)

from buglens.symbolic.verifier import are_equivalent


expression = r"\frac{1}{2}+\frac{1}{3}*\frac{1}{4}"

node = parse(expression)

result = apply_composite_b1_b3(node)

print("COMPOSITE REPLAY TESTING\n")

print("Input:", expression)

if result.applicable:

    print("Applicable:", result.applicable)
    print("Bug Families:", [
        bug.value for bug in result.bug_ids
    ])

    print("Faulty Answer:", result.predicted_expression)

    print("\nTrace Steps:")

    for step in result.trace_steps:
        print(step)

    verification = are_equivalent(
        result.predicted_expression,
        "1/10"
    )

    if verification.status == EquivalenceStatus.EQUIVALENT:
        print("\nPASS: Combined faulty answer verified")
        print("Total Passed: 1/1")

    else:
        print("\nFAIL: Incorrect combined answer")

else:

    print("FAIL: Composite operator not applicable")