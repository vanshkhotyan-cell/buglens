"""Deterministic next-activity decisions over newest-first, learner-scoped observations."""

from dataclasses import dataclass

from buglens.pedagogy.remediation import FAMILIES

IDS = tuple(f.replay_id for f in FAMILIES)
BANDS = ("foundation", "intermediate", "advanced")
NAMES = dict(
    zip(
        IDS,
        (
            "Fraction addition",
            "Binomial squares",
            "Operator precedence",
            "Bracket subtraction",
            "Solving equations",
        ),
        strict=True,
    )
)


@dataclass(frozen=True)
class Recommendation:
    activity: str
    family: str
    band: str
    reason: str


def difficulty_history(events, family, *, promote=3, reduce=2):
    """Replay verified practice/review observations; consume streaks at each threshold."""
    level = correct = errors = 0
    progression = [BANDS[0]]
    for e in reversed(events):
        if e["family"] != family or e["kind"] not in ("practice", "review"):
            continue
        if e["evidence"] == "correct":
            correct, errors = correct + 1, 0
            if correct == promote:
                level, correct = min(2, level + 1), 0
        elif e["evidence"] == "bug":
            errors, correct = errors + 1, 0
            if errors == reduce:
                level, errors = max(0, level - 1), 0
        if progression[-1] != BANDS[level]:
            progression.append(BANDS[level])
    return progression, correct, errors


def band_for(events, family, *, promote=3, reduce=2):
    progression, _, _ = difficulty_history(events, family, promote=promote, reduce=reduce)
    return progression[-1]


def recent_recurrences(events):
    """Observed bug after a successful remediation, among the latest 8 classified responses."""
    remediated = set()
    flags = []
    for e in reversed(events):
        family = e["family"]
        if e["kind"] == "learn" and e["after"] < 0.5:
            remediated.add(family)
        if e["evidence"] in ("correct", "bug"):
            flags.append(family if family in remediated and e["evidence"] == "bug" else None)
    return {f for f in flags[-8:] if f}


def recommend(
    events, estimates, due=(), *, confirmed=None, pending_probe=None, served=(), available=IDS
):
    """served contains newest-first actual family deliveries for this session."""
    eligible = [f for f in IDS if f in available]
    if not eligible:
        return None

    def choice(activity, family, reason):
        return Recommendation(activity, family, band_for(events, family), reason)

    for family in due:
        if family in eligible:
            return choice("review", family, "An earlier remediation is eligible for spaced review.")
    if pending_probe:
        return Recommendation(
            "probe",
            "",
            "",
            "The replay is ambiguous. Answer the outstanding follow-up before targeted teaching.",
        )

    verified = [e for e in events if e["evidence"] in ("bug", "correct")]
    observed = {e["family"] for e in verified}
    candidates = [f for f in eligible if f in observed or f == confirmed]
    recent = list(served[:8])
    # After eight deliveries, reserve the next opportunity for an absent family.
    if len(recent) == 8:
        waiting = [f for f in eligible if f not in recent]
        if waiting:
            oldest = max(waiting, key=lambda f: served.index(f) if f in served else len(served))
            return choice("practice", oldest, "Rotate practice so every family gets a turn.")
    if not candidates:
        family = max(eligible, key=lambda f: served.index(f) if f in served else len(served))
        return choice(
            "practice", family, "General practice · neutral selection without a diagnosis."
        )
    recurrence = recent_recurrences(events)
    reason = ""
    if (
        len(candidates) > 1
        and len(recent) >= 2
        and recent[0] == recent[1]
        and recent[0] in candidates
    ):
        candidates.remove(recent[0])
        reason = "Two recent items covered the same family. Interleave another evidenced family."
    latest = {}
    for e in verified:
        latest.setdefault(e["family"], e["evidence"])
    family = max(
        candidates,
        key=lambda f: (
            latest.get(f) == "bug",
            f in recurrence,
            f == confirmed,
            estimates.get(f, 0),
        ),
    )
    if not reason:
        if family == confirmed:
            reason = "Targeted practice follows the confirmed symbolic replay."
        elif family in recurrence:
            reason = "A rule error recurred after a previously recorded remediation."
        elif latest.get(family) == "bug":
            reason = "The latest classified response in this family matched its rule error."
        elif estimates:
            reason = "Practice selected from your provisional learner estimates and classified responses."
        else:
            reason = "Your classified response provides a starting point for more practice."
    return choice("practice", family, reason)
