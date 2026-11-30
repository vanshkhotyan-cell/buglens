"""Bounded, offline practice sampling and verification for the five teaching families."""

from collections.abc import Callable, Container
from dataclasses import dataclass
from functools import lru_cache
from random import Random
import re

from buglens.pedagogy.question_identity import HISTORY_WINDOW, fingerprint, remember_question
from buglens.pedagogy.remediation import Example, Family, worked
from buglens.symbolic.ast import EqNode
from buglens.symbolic.operators import evaluate_numeric, run_all_operators
from buglens.symbolic.parser import parse
from buglens.symbolic.scope import scope_gate


@dataclass(frozen=True)
class PracticeItem:
    example: Example
    fingerprint: str
    source: str


@dataclass(frozen=True)
class Selection:
    item: PracticeItem | None
    rejected: int
    duplicates: int


def sample(family: Family, rng: Random) -> str:
    draw = rng.randint
    if family.id == "B1_FRAC_ADD":
        b, d = draw(2, 12), draw(2, 12)
        return f"{draw(1, b - 1)}/{b}+{draw(1, d - 1)}/{d}"
    if family.id == "B2_BINOM_SQ":
        first = "x" if rng.randrange(2) else draw(1, 15)
        return f"({first}+{draw(1, 15)})^2"
    if family.id == "B3_NO_PREC":
        return f"{draw(1, 15)}+{draw(1, 9)}*{draw(0, 9)}"
    if family.id == "B4_NEG_BRACKET":
        return f"{draw(2, 20)}-({draw(1, 12)}-{draw(1, 12)})"
    if family.id == "B5_TRANSP_SIGN":
        return f"x+{draw(1, 12)}={draw(0, 20)}"
    raise ValueError("Unsupported practice family")


def verify(family: Family, raw: str) -> Example | None:
    """Require a bounded worked solution and a sole applicable, corroborated replay."""
    if len(raw) > 120 or any(int(n) > 25 for n in re.findall(r"[0-9]+", raw)):
        return None
    example = worked(family, raw)
    if example is None or example.value == example.wrong_value:
        return None
    node = parse(example.question)
    if family.id not in scope_gate(node).eligible_families:
        return None
    applicable = [r for r in run_all_operators(node) if r.applicable]
    if len(applicable) != 1 or applicable[0].bug_id != family.replay_id:
        return None
    predicted = applicable[0].predicted_expression
    if example.value.free_symbols:
        # The binomial operator retains unsimplified powers in its LaTeX trace.
        expected = example.wrong.split("=")[0].replace("^2", "^{2}")
        if not predicted or predicted.replace(" ", "") != expected.replace(" ", ""):
            return None
    elif not predicted or evaluate_numeric(parse(predicted)) != example.wrong_value:
        return None
    if (
        not isinstance(node, EqNode)
        and not example.value.free_symbols
        and evaluate_numeric(node) != example.value
    ):
        return None
    return example


def select_item(
    family: Family,
    excluded: Container[str],
    rng: Random,
    *,
    sampler: Callable[[Family, Random], str | None] = sample,
    attempts: int = 32,
    authored_fallback: bool = True,
) -> Selection:
    rejected = duplicates = 0

    def candidate(raw, source):
        nonlocal rejected, duplicates
        try:
            example = verify(family, raw) if raw else None
        except (ValueError, ArithmeticError):
            example = None
        if example is None:
            rejected += 1
            return None
        key = fingerprint(example.question)
        if key in excluded:
            duplicates += 1
            return None
        return PracticeItem(example, key, source)

    if isinstance(sampler, BandSampler):
        for raw in sampler.candidates(family, rng):
            if item := candidate(raw, "Verified dynamic practice"):
                return Selection(item, rejected, duplicates)
        return Selection(None, rejected, duplicates)

    for _ in range(attempts):
        try:
            raw = sampler(family, rng)
        except (ValueError, ArithmeticError, OSError):
            raw = None
        if item := candidate(raw, "Verified dynamic practice"):
            return Selection(item, rejected, duplicates)
    for raw in family.practice if authored_fallback else ():
        if item := candidate(raw, "Verified authored fallback"):
            return Selection(item, rejected, duplicates)
    return Selection(None, rejected, duplicates)


def issue_item(
    family, excluded, rng, *, db=None, learner=None, guest_history=None, sampler=sample, band=None
):
    """Select and reserve atomically for a profile, or update the caller's guest history."""
    if band is not None:
        sampler = band_sampler(band)
    if db is None:
        recent = guest_history.setdefault(family.id, [])
        result = select_item(
            family, set(recent) | excluded, rng, sampler=sampler, authored_fallback=band is None
        )
        if result.item:
            recent.append(result.item.fingerprint)
            del recent[:-HISTORY_WINDOW]
        return result.item
    with db.connection(write=True) as conn:
        params = (learner, family.replay_id)
        recent = {
            row[0]
            for row in conn.execute(
                "SELECT fingerprint FROM practice_history WHERE learner=? AND family=?", params
            )
        }
        item = select_item(
            family, recent | excluded, rng, sampler=sampler, authored_fallback=band is None
        ).item
        if item:
            remember_question(conn, learner, family.replay_id, item.fingerprint)
        return item


@lru_cache(maxsize=15)
def band_pool(family, band):
    """Canonical parameter combinations within the original 25-operand bound."""
    level = ("foundation", "intermediate", "advanced").index(band)
    if family == "B1_FRAC_ADD":
        # Equal units, nested units, then unlike units requiring conversion of both terms.
        pairs = ((b, d) for b in range(2, 17) for d in range(b, 26))
        return tuple(
            f"{a}/{b}+{c}/{d}"
            for b, d in pairs
            if (b == d, d > b and d % b == 0, d % b != 0)[level]
            for a in range(1, min(b, 8))
            for c in range(a if b == d else 1, min(d, 10))
        )
    if family == "B2_BINOM_SQ":
        if level == 0:
            return tuple(f"({a}+{b})^2" for a in range(1, 16) for b in range(a, 16))
        coefficients = range(1, 7) if level == 1 else range(7, 16)
        return tuple(
            f"({'x' if a == 1 else str(a) + '*x'}+{b})^2"
            for a in coefficients
            for b in range(1, 26)
        )
    if family == "B3_NO_PREC":
        factors = (range(2, 6), range(6, 13), range(13, 26))[level]
        return tuple(
            f"{a}+{b}*{c}" for a in range(1, 16) for b in factors for c in factors if b <= c
        )
    if family == "B4_NEG_BRACKET":
        limits = (range(2, 10), range(10, 26), range(2, 25))[level]
        return tuple(
            f"{a}-({b}-{c})"
            for a in limits
            for b in limits
            for c in (range(b + 1, 26) if level == 2 else range(1, b + 1))
        )
    if family == "B5_TRANSP_SIGN":
        offsets = (range(1, 11), range(11, 25), range(5, 26))[level]
        return tuple(
            f"x+{a}={b}"
            for a in offsets
            for b in (range(a, a + 11) if level == 0 else range(a, 26) if level == 1 else range(a))
        )
    raise ValueError("Unsupported practice family")


@dataclass(frozen=True)
class BandSampler:
    band: str

    def candidates(self, family, rng):
        pool = band_pool(family.id, self.band)
        start = rng.randrange(len(pool))
        direction = rng.choice((-1, 1))
        for offset in range(len(pool)):
            yield pool[(start + direction * offset) % len(pool)]

    def __call__(self, family, rng):
        return next(self.candidates(family, rng))


def band_sampler(band):
    return BandSampler(band)
