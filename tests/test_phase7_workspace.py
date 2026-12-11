from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from buglens.pedagogy.bkt_tracer import MisconceptionTracer
from buglens.pedagogy.learner_progress import practice_metrics
from buglens.pedagogy.review_queue import review_queue

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("BUGLENS_LEARNER_DB", str(tmp_path / "records.db"))
    return AppTest.from_file(str(APP)).run()


def route(ui, name):
    ui.radio(key="page").set_value(name).run()
    assert not ui.exception


def click(ui, label):
    next(b for b in ui.button if b.label == label).click().run()
    assert not ui.exception


def test_navigation_and_empty_state(ui):
    assert not ui.sidebar.radio
    assert ui.main.radio(key="page").options == [
        "Overview",
        "AI Tutor",
        "Reasoning Review",
        "Adaptive Practice",
        "My Progress",
        "Review Queue",
        "Judge Console",
        "Research Analytics",
    ]
    route(ui, "My Progress")
    click(ui, "Open Overview")
    click(ui, "Create anonymous profile")
    assert [m.value for m in ui.metric] == ["0", "0", "—", "0"]
    route(ui, "My Progress")
    assert len(ui.table[0].value) == 5
    assert any("No learning events" in msg.value for msg in ui.info)
    route(ui, "Review Queue")
    assert any("due for retention review" in msg.value for msg in ui.markdown)


def test_metric_denominator():
    events = [
        {"kind": kind, "evidence": evidence}
        for kind, evidence in [
            ("practice", "correct"),
            ("practice", "bug"),
            ("practice", "other"),
            ("practice", "impossible"),
            ("review", "correct"),
            ("learn", None),
            ("diagnostic", "bug"),
        ]
    ]
    assert practice_metrics(events) == (2, 1)


def test_review_advances_and_updates_only_this_learner(ui, tmp_path):
    db = MisconceptionTracer(tmp_path / "records.db")
    learner, other = db.create_learner(), db.create_learner()
    db.start_session(learner, "previous")
    for family in ("fraction_add", "transposition_sign"):
        db.observe(learner, "previous", family, family, "bug")
        db.observe(learner, "previous", family, family, "correct", kind="practice", completed=True)
    route(ui, "Overview")
    ui.text_input(key="resume_learner_id").set_value(learner).run()
    click(ui, "Resume profile")
    assert [m.value for m in ui.metric] == ["2", "2", "100.0%", "2"]
    click(ui, "Recommended next activity · Review Queue")
    session = ui.session_state["memory_session"]
    for item in review_queue(db, learner, session):
        assert ui.subheader[0].value.endswith(item.family)
        next(t for t in ui.text_input if t.label == "Review answer").set_value(
            str(ui.session_state["live_review_item"].example.value)
        ).run()
        click(ui, "Submit review")
        ui.run()
    assert any("due for retention review" in msg.value for msg in ui.markdown)
    route(ui, "My Progress")
    assert len(ui.dataframe[1].value) == 2
    assert set(ui.dataframe[1].value["Evidence"]) == {"correct"}
    assert len(ui.dataframe[2].value) == 2
    assert not db.history(other)
