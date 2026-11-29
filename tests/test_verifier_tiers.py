import sympy as sp

from buglens.symbolic.verifier import (
    tier1,
    tier2,
    tier3
)

from buglens.symbolic.parser import parse
from buglens.symbolic.verifier import ast_to_sympy


passed = 0

print("VERIFIER TIER TESTING\n")


# Tier 1 Testing
first = ast_to_sympy(parse("(x+1)^2"))
second = ast_to_sympy(parse("x^2+2*x+1"))

if tier1(first, second):
    print("PASS: Tier 1 - Equivalent expressions")
    passed += 1
else:
    print("FAIL: Tier 1")


# Tier 1 Non-equivalent
first = ast_to_sympy(parse("x+1"))
second = ast_to_sympy(parse("x+2"))

if not tier1(first, second):
    print("PASS: Tier 1 - Non-equivalent expressions")
    passed += 1
else:
    print("FAIL: Tier 1 non-equivalent")


# Tier 2 Testing
x = sp.Symbol("x")

difference = x**2 - 2

if tier2(difference) is False:
    print("PASS: Tier 2 - Detects numerical difference")
    passed += 1
else:
    print("FAIL: Tier 2")


# Tier 2 Numerical identity check
difference = sp.sin(x)**2 + sp.cos(x)**2 - 1

if tier2(difference) is True:
    print("PASS: Tier 2 - Numerical identity samples")
    passed += 1
else:
    print("FAIL: Tier 2 numerical samples")


# Tier 3 Testing
difference = sp.sin(x)**2 + sp.cos(x)**2 - 1

result = tier3(difference)

if result is True:
    print("PASS: Tier 3 - Simplification")
    passed += 1
else:
    print("FAIL: Tier 3")


print(f"\nTotal Passed: {passed}/5")
print("Testing Complete!")