from fractions import Fraction
from random import Random
import re

import pytest

from buglens.pedagogy.adaptive_policy import BANDS
from buglens.pedagogy.practice_provider import band_pool, band_sampler, select_item
from buglens.pedagogy.question_identity import fingerprint
from buglens.pedagogy.remediation import FAMILIES, X


@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("family", FAMILIES)
def test_fresh_hundred_and_reference_values(family, band):
    seen = set()
    rng = Random(12)
    for _ in range(100):
        selection = select_item(
            family, seen, rng, sampler=band_sampler(band), authored_fallback=False
        )
        assert selection.rejected == 0
        item = selection.item
        assert item and item.fingerprint not in seen
        seen.add(item.fingerprint)
        q = item.example.question
        n = list(map(int, re.findall(r"\d+", q)))
        match family.replay_id:
            case "fraction_add":
                a, b, c, d = n
                value = Fraction(a, b) + Fraction(c, d)
            case "binomial_expand":
                # Three substitutions determine a polynomial of degree at most two.
                for x in (-2, 0, 3):
                    if "x" in q:
                        coefficient, b = (1, n[0]) if len(n) == 2 else n[:2]
                        a = coefficient * x
                    else:
                        a, b = n[:2]
                    assert item.example.value.subs(X, x) == (a + b) ** 2
                    assert item.example.wrong_value.subs(X, x) == a * a + b * b
                continue
            case "operator_precedence":
                a, b, c = n
                value = a + b * c
            case "unary_minus_distrib":
                a, b, c = n
                value = a - b + c
            case "transposition_sign":
                a, b = n
                value = b - a
        assert item.example.value == value


def test_full_pool_exhaustion_never_repeats():
    family = FAMILIES[1]
    excluded = {fingerprint(q) for q in band_pool(family.id, "foundation")}
    result = select_item(family, excluded, Random(1), sampler=band_sampler("foundation"))
    assert result.item is None and result.duplicates == len(excluded)
