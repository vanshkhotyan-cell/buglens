from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import pytest
from streamlit.testing.v1 import AppTest

from buglens.pedagogy import practice_provider as provider
from buglens.pedagogy.bkt_tracer import MisconceptionTracer
from buglens.pedagogy.practice_provider import HISTORY_WINDOW, issue_item, select_item, verify
from buglens.pedagogy.question_identity import fingerprint
from buglens.pedagogy.remediation import FAMILIES
from buglens.pedagogy.review_queue import classify
from buglens.schemas import ReplayOutput
from buglens.symbolic.operators import run_all_operators
from buglens.symbolic.parser import parse


@pytest.mark.parametrize("family", FAMILIES, ids=lambda f: f.id)
def test_reproducible_distinct_verified_questions(family):
    seen = set()
    for seed in range(20):
        selected = select_item(family, seen, Random(seed))
        assert selected == select_item(family, seen, Random(seed))
        item = selected.item
        assert item.source == "Verified dynamic practice" and item.fingerprint not in seen
        seen.add(item.fingerprint)
        example = item.example
        assert classify(example, str(example.value)) == "correct"
        assert classify(example, str(example.wrong_value)) == "bug"
        assert classify(example, "I am unsure") == "other"
        applicable = [r for r in run_all_operators(parse(example.question)) if r.applicable]
        assert [r.bug_id for r in applicable] == [family.replay_id]


@pytest.mark.parametrize(
    ("i", "raw", "correct", "wrong"),
    [
        (0, "2/3+1/6", "5/6", "1/3"),
        (1, "(x+5)^2", "25+10x+x²", "25+x^2"),
        (2, "3+4*2", "11", "14"),
        (3, "9-(4-2)", "7", "3"),
        (4, "x+8=3", "x=-5", "x=11"),
    ],
)
def test_independent_answer_keys(i, raw, correct, wrong):
    example = verify(FAMILIES[i], raw)
    assert classify(example, correct) == "correct"
    assert classify(example, wrong) == "bug"


@pytest.mark.parametrize(
    ("i", "raw"),
    [(0, "1/0+1/3"), (2, "7+2*1"), (3, "9-(2-0)"), (2, "999+2*3"), (0, "x+2=5"), (1, "print(42)")],
)
def test_invalid_candidate(i, raw):
    assert verify(FAMILIES[i], raw) is None


def test_rival_and_unconfirmed_prediction(monkeypatch):
    family = FAMILIES[2]
    target = ReplayOutput(family.replay_id, True, "14", ())
    rival = ReplayOutput("fraction_add", True, "14", ())
    monkeypatch.setattr(provider, "run_all_operators", lambda node: [target, rival])
    assert verify(family, "3+4*2") is None
    monkeypatch.setattr(provider, "run_all_operators", lambda node: [rival])
    assert verify(family, "3+4*2") is None


@pytest.mark.parametrize("family", FAMILIES)
def test_fallback_and_exhaustion(family):
    def unavailable(*args):
        raise OSError("provider unavailable")

    excluded = {fingerprint(family.anchor)}
    for raw in family.practice:
        result = select_item(family, excluded, Random(8), sampler=unavailable, attempts=2)
        assert result.rejected == 2
        assert result.item.source == "Verified authored fallback"
        assert result.item.fingerprint == fingerprint(raw)
        excluded.add(result.item.fingerprint)
    assert select_item(family, excluded, Random(8), attempts=0).item is None


def test_structure():
    assert fingerprint("1/4 + 2/3") == fingerprint(r"\frac{2}{3}+\frac{1}{4}")
    assert fingerprint("3 + 4 × 2") == fingerprint("(2*4)+3")
    assert fingerprint("9-(4-2)") != fingerprint("(9-4)-2")


def test_guest_and_persistent_history(tmp_path):
    family = FAMILIES[0]
    guest = {}
    guest_item = issue_item(family, set(), Random(8), guest_history=guest)
    assert issue_item(family, set(), Random(8), guest_history=guest) != guest_item
    db = MisconceptionTracer(tmp_path / "records")
    learner, other = db.create_learner(), db.create_learner()

    def issue(_):
        return issue_item(family, set(), Random(8), db=db, learner=learner)

    with ThreadPoolExecutor(2) as executor:
        pair = list(executor.map(issue, range(2)))
    assert len({item.fingerprint for item in pair}) == 2 and guest_item in pair
    reopened = MisconceptionTracer(db.path)
    assert issue_item(family, set(), Random(8), db=reopened, learner=learner) not in pair
    assert issue_item(family, set(), Random(8), db=db, learner=other) == guest_item
    demo = MisconceptionTracer(tmp_path / "demo")
    assert (
        issue_item(family, set(), Random(8), db=demo, learner=demo.create_learner()) == guest_item
    )
    for seed in range(HISTORY_WINDOW + 2):
        issue_item(family, set(), Random(seed), db=db, learner=learner)
    with db.connection() as conn:
        assert (
            conn.execute(
                "SELECT count(*) FROM practice_history WHERE learner=?", (learner,)
            ).fetchone()[0]
            == HISTORY_WINDOW
        )
    db.clear_learner(learner, confirmed=True)
    with db.connection() as conn:
        assert conn.execute("SELECT learner FROM practice_history").fetchall()[0][0] == other
        assert conn.execute("SELECT count(*) FROM practice_history").fetchone()[0] == 1


def test_standalone_practice_and_reruns(tmp_path, monkeypatch):
    monkeypatch.setenv("BUGLENS_LEARNER_DB", str(tmp_path / "profile"))
    ui = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/streamlit_app.py")).run()

    def route(page):
        ui.radio(key="page").set_value(page).run()

    def click(label):
        next(b for b in ui.button if b.label == label).click().run()
        assert not ui.exception

    route("Overview")
    click("Create anonymous profile")
    route("Adaptive Practice")
    assert "neutral" in ui.caption[0].value
    issued = ui.session_state["practice_item"]
    ui.text_input(key="input_answer").set_value(str(issued.example.value)).run()
    route("My Progress")
    route("Adaptive Practice")
    assert issued == ui.session_state["practice_item"]
    ui.text_area(key="input_explanation").set_value("I checked the calculation.").run()
    click("Verify & Save Practice Response ->")
    ui.run()
    assert ui.session_state["reflection"]["outcome"] == "correct"
    db = ui.session_state["memory_store"]
    assert [e["kind"] for e in db.history(ui.session_state["learner"])] == ["practice"]
    click("Continue practice")
    assert "learner estimates" in ui.caption[0].value
    assert ui.session_state["practice_item"].fingerprint != issued.fingerprint
    assert not ui.text_input(key="input_answer").value
    second = ui.session_state["practice_item"]
    click("Generate next question")
    assert ui.session_state["practice_item"].fingerprint != second.fingerprint


def test_review_completion_refreshes_the_history_window(tmp_path):
    db = MisconceptionTracer(tmp_path / "records")
    learner = db.create_learner()
    db.start_session(learner, "review")
    family = FAMILIES[0]
    original = issue_item(family, set(), Random(4), db=db, learner=learner)
    for seed in range(HISTORY_WINDOW):
        issue_item(family, {original.fingerprint}, Random(seed), db=db, learner=learner)

    def remembered():
        with db.connection() as conn:
            return [
                r[0]
                for r in conn.execute(
                    "SELECT fingerprint FROM practice_history WHERE learner=? ORDER BY rowid DESC",
                    (learner,),
                )
            ]

    assert original.fingerprint not in remembered()
    assert db.observe(
        learner,
        "review",
        family.replay_id,
        "one",
        "correct",
        kind="review",
        question_key=original.fingerprint,
    )
    assert remembered()[0] == original.fingerprint and len(remembered()) == HISTORY_WINDOW
    assert not db.observe(
        learner,
        "review",
        family.replay_id,
        "retry",
        "correct",
        kind="review",
        question_key=original.fingerprint,
    )
    assert len(db.history(learner)) == 1
