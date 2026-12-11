from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from buglens.pedagogy.adaptive_policy import recommend
from buglens.pedagogy.bkt_tracer import MisconceptionTracer
from buglens.pedagogy.learner_progress import family_summary
from buglens.pedagogy.review_queue import review_queue

F = "fraction_add"
APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"


def test_reconstructed_progress_and_recurrence(tmp_path):
    path = tmp_path / "revision"
    db = MisconceptionTracer(path)
    learner = db.create_learner()
    db.start_session(learner, "one")
    db.observe(learner, "one", F, "diagnosis", "bug")
    for i in range(4):
        db.observe(learner, "one", F, str(i), "correct", kind="practice", completed=i == 0)
    db = MisconceptionTracer(path)
    db.start_session(learner, "two")
    db.observe(learner, "two", F, "uncertain", "other", kind="review")
    row = family_summary(db.history(learner))[0]
    assert row["Difficulty progression"] == "foundation → intermediate"
    assert row["Current correct streak"] == 1
    assert row["Practice correct / classified"] == "4/4"
    assert row["Verified responses"] == 5 and row["Correct responses"] == 4
    assert not row["Observed recurrence"]
    for i in range(2):
        db.observe(learner, "two", F, "error" + str(i), "bug", kind="practice")
    events = db.history(learner)
    row = family_summary(events)[0]
    assert row["Difficulty progression"].endswith("intermediate → foundation")
    assert row["Observed recurrence"] and row["Practice correct / classified"] == "4/6"
    assert recommend(events, db.prior(learner).active).family == F


def test_end_resume_skip_and_switch(tmp_path, monkeypatch):
    path = tmp_path / "profiles"
    monkeypatch.setenv("BUGLENS_LEARNER_DB", str(path))
    ui = AppTest.from_file(str(APP)).run()

    def click(label):
        next(b for b in ui.button if b.label == label).click().run()
        assert not ui.exception

    def route(page):
        ui.radio(key="page").set_value(page).run()

    route("Overview")
    click("Create anonymous profile")
    learner = ui.session_state["learner"]
    route("AI Tutor")
    ui.text_input(key="input_attempt").set_value("5/5").run()
    click("Confirm question and attempt")
    click("Open reasoning review")
    click("Continue to practice")
    item = ui.session_state["practice_item"]
    ui.text_input(key="input_answer").set_value(str(item.example.value)).run()
    ui.text_area(key="input_explanation").set_value("I added equal-sized parts.").run()
    click("Verify & Save Practice Response ->")
    route("Overview")
    click("End session")
    route("Overview")
    ui.text_input(key="resume_learner_id").set_value(learner).run()
    click("Resume profile")
    click("Recommended next activity · Review Queue")
    review = ui.session_state["live_review_item"]
    assert review.fingerprint != item.fingerprint
    db = MisconceptionTracer(path)
    session = ui.session_state["memory_session"]
    before = db.history(learner)
    assert db.prior(learner).active[F] == pytest.approx(0.3825)
    route("My Progress")
    route("Review Queue")
    assert review == ui.session_state["live_review_item"]
    click("Skip this review")
    assert db.history(learner) == before and review_queue(db, learner, session)
    click("Revisit deferred reviews")
    next(t for t in ui.text_input if t.label == "Review answer").set_value(
        str(review.example.value)
    ).run()
    click("Submit review")
    assert not review_queue(db, learner, session)
    route("My Progress")
    assert family_summary(db.history(learner))[0]["Verified responses"] == 3
    route("Overview")
    click("End session")
    route("Overview")
    click("Create anonymous profile")
    assert not db.history(ui.session_state["learner"])
    assert db.history(learner)


def test_guest_memory_isolated_from_other_sessions_and_profiles():
    guest, other = MisconceptionTracer(None), MisconceptionTracer(None)
    learner = guest.create_learner()
    guest.start_session(learner, "guest")
    guest.observe(learner, "guest", F, "g", "bug")
    assert guest.prior(learner).active[F] == pytest.approx(0.9)
    assert not other.history(learner) and not other.prior(learner).active
