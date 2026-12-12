from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = str(Path(__file__).resolve().parent.parent / "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from demo_flow import DEMO_SEED, run_scripted_demo  # noqa: E402
from multisession_view import summarize_bkt_history  # noqa: E402


def test_scripted_demo_deterministic_three_turns() -> None:
    first = run_scripted_demo(DEMO_SEED)
    second = run_scripted_demo(DEMO_SEED)
    assert len(first) == 3
    assert [t["submission"] for t in first] == [t["submission"] for t in second]
    assert first[0]["submission"]["attempt"] == "3/7"


def test_summarize_bkt_history_relapse_and_resolved() -> None:
    class Ev:
        def __init__(self, bug_id: str, resolved: bool) -> None:
            self.bug_id = bug_id
            self.resolved = resolved

    events = [
        Ev("fraction_add", False),
        Ev("fraction_add", True),
        Ev("fraction_add", False),
        Ev("binomial_expand", True),
    ]
    rows = {
        r["Topic"]: r
        for r in summarize_bkt_history(
            events,
            {"fraction_add": 0.61, "binomial_expand": 0.20},
        )
    }
    assert rows["Fraction Addition"]["State"] == "relapse"
    assert rows["Expanding Binomial Squares"]["State"] == "resolved"
