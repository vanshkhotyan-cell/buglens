"""Review once per later session within 30 days of successful targeted remediation."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from fractions import Fraction
import re

from buglens.pedagogy.bkt_tracer import MisconceptionTracer
from buglens.pedagogy.remediation import FAMILIES, Example, X, worked


def matches_answer(value, answer: str, *, equation=False) -> bool:
    """Match a bounded number or canonical expanded polynomial without evaluating text."""
    if len(answer) > 100 or re.search(r"\d\s+\d", answer):
        return False
    compact = answer.strip().lower().replace(" ", "").replace("−", "-")
    if equation:
        compact = compact.removeprefix("x=")
    canonical = str(value).replace(" ", "")
    if compact.replace("^", "**") == canonical:
        return True
    if getattr(value, "free_symbols", None):
        # Compare coefficients of bounded expanded quadratics without evaluating input.
        compact = compact.replace("**", "^").replace("²", "^2")
        term = r"(?:(?:\d{1,6}\*?)?x(?:\^2)?|\d{1,6})"
        if not re.fullmatch(rf"[+-]?{term}(?:[+-]{term})*", compact):
            return False
        coefficients = [0, 0, 0]
        for sign, body in re.findall(rf"([+-]?)({term})", compact):
            degree = 2 if "^2" in body else int("x" in body)
            coefficient = body.split("x")[0].rstrip("*")
            coefficients[degree] += (-1 if sign == "-" else 1) * int(coefficient or "1")
        return all(value.coeff(X, degree) == c for degree, c in enumerate(coefficients))
    if re.fullmatch(r"[+-]?\d{1,12}(?:/\d{1,12}|\.\d{1,12})?", compact):
        try:
            return Fraction(compact) == value
        except ZeroDivisionError:
            pass
    return False


def classify(example: Example, answer: str) -> str:
    if example.value != example.wrong_value:
        for label, value in (("correct", example.value), ("bug", example.wrong_value)):
            if matches_answer(value, answer, equation="=" in example.question):
                return label
    return "other"


@dataclass(frozen=True)
class ReviewItem:
    family: str
    example: Example


def review_queue(
    tracer: MisconceptionTracer, learner: str, session: str, *, now=None
) -> list[ReviewItem]:
    cutoff = ((now or datetime.now(UTC)) - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
    with tracer.connection() as db:
        rows = db.execute(
            """
            SELECT s.family, count(r.id) AS reviews, coalesce(max(r.rowid),0) AS last_review
            FROM states s LEFT JOIN events r ON r.learner=s.learner AND r.family=s.family AND r.kind='review'
            WHERE s.learner=? AND s.active BETWEEN 0.15 AND 0.40
            AND EXISTS (SELECT 1 FROM events e JOIN sessions old ON old.learner=e.learner AND old.id=e.session
                JOIN sessions current ON current.learner=e.learner AND current.id=?
                WHERE e.learner=s.learner AND e.family=s.family AND e.kind='learn'
                AND e.after<0.5 AND e.created>=? AND old.rowid<current.rowid
                AND NOT EXISTS (SELECT 1 FROM events later WHERE later.learner=e.learner
                    AND later.family=e.family AND later.rowid>e.rowid AND later.evidence='bug'))
            GROUP BY s.family HAVING sum(CASE WHEN r.session=? THEN 1 ELSE 0 END)=0
            ORDER BY last_review,s.family
        """,
            (learner, session, cutoff, session),
        ).fetchall()
    families = {f.replay_id: f for f in FAMILIES}
    items = []
    for row in rows:
        family = families[row["family"]]
        prompt = family.practice[(1 + row["reviews"]) % len(family.practice)]
        example = worked(family, prompt)
        if example is None:
            raise ValueError("Unsupported review prompt")
        items.append(ReviewItem(family.replay_id, example))
    return items
