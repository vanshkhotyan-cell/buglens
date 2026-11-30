"""Read-only summaries of one anonymous learner's newest-first tracer events."""

from buglens.pedagogy.adaptive_policy import NAMES, difficulty_history


def practice_metrics(events):
    classified = [
        e for e in events if e["kind"] == "practice" and e["evidence"] in ("correct", "bug")
    ]
    correct = sum(e["evidence"] == "correct" for e in classified)
    return len(classified), correct


def remediation_indicators(events):
    """Count families with a low post-remediation estimate and subsequent observed errors."""
    resolved = set()
    recurring = set()
    for event in reversed(events):
        family = event["family"]
        if event["kind"] == "learn" and event["after"] < 0.5:
            resolved.add(family)
        elif event["evidence"] == "bug" and family in resolved:
            recurring.add(family)
    return len(resolved), len(recurring)


def family_summary(events):
    rows = []
    for family, name in NAMES.items():
        history = [e for e in events if e["family"] == family]
        classified = [e for e in history if e["evidence"] in ("correct", "bug")]
        attempts, correct = practice_metrics(history)
        bands, hits, errors = difficulty_history(history, family)
        _, recurrence = remediation_indicators(history)
        rows.append(
            {
                "Family": name,
                "Verified responses": len(classified),
                "Correct responses": sum(e["evidence"] == "correct" for e in classified),
                "Practice correct / classified": f"{correct}/{attempts}" if attempts else "—",
                "Difficulty progression": " → ".join(bands),
                "Current correct streak": hits,
                "Current rule-error streak": errors,
                "Observed recurrence": bool(recurrence),
            }
        )
    return rows
