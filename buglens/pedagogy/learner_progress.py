"""Read-only summaries of one anonymous learner's newest-first tracer events."""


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
