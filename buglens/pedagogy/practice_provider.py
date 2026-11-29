"""Bounded, offline practice sampling and verification for the five teaching families."""

from collections.abc import Callable, Container
from dataclasses import dataclass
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
        if not predicted or predicted.replace(" ", "") != expected:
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


def band_sampler(band):
    """Use the unchanged two-argument sampling boundary with band-specific parameters."""
    ranges = {"foundation": (2, 5), "intermediate": (6, 12), "advanced": (13, 25)}
    lo, hi = ranges[band]

    def draw(family, rng):
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if family.id == "B1_FRAC_ADD":
            d = a if band == "foundation" else rng.choice([v for v in range(lo, hi + 1) if v != a])
            return f"{rng.randrange(1, a)}/{a}+{rng.randrange(1, d)}/{d}"
        if family.id == "B2_BINOM_SQ":
            first = "x" if band != "foundation" else a
            return f"({first}+{b})^2"
        if family.id == "B3_NO_PREC":
            return f"{a}+{b}*{rng.randint(2, 5)}"
        if family.id == "B4_NEG_BRACKET":
            c = rng.randint(b + 1, b + 12) if band == "advanced" else rng.randint(1, b)
            return f"{a}-({b}-{c})"
        if family.id == "B5_TRANSP_SIGN":
            rhs = rng.randrange(a) if band == "advanced" else rng.randint(a, hi)
            return f"x+{a}={rhs}"
        return None

    return draw
