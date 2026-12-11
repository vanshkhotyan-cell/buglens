from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from buglens.pedagogy.live_replay import replay_attempt
from buglens.pedagogy.remediation import build_lesson

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.mark.parametrize(
    ("question", "wrong", "correct"),
    [
        ("2/3 + 1/4", "3/7", "11/12"),
        ("(x+3)^2", "x^2+9", "x^2+6x+9"),
        ("1+2×0", "0", "1"),
        ("10-(5-5)", "0", "10"),
        ("x+5=5", "x=10", "x=0"),
    ],
)
def test_confirmed_live_workflow(question, wrong, correct):
    ui = AppTest.from_file(str(APP)).run()
    ui.radio(key="page").set_value("AI Tutor").run()
    ui.radio(key="input_source").set_value("Type Your Own Question").run()
    ui.text_input(key="input_custom").set_value(question).run()
    ui.text_input(key="input_attempt").set_value(wrong).run()
    assert "diagnosis" not in ui.session_state
    next(b for b in ui.button if b.label == "Confirm question and attempt").click().run()
    decision = ui.session_state["diagnosis"]
    assert decision.action == "TEACH" and decision.confidence >= 0.8
    lesson = build_lesson(question, decision)
    assert lesson.replay.matches_student and lesson.replay.trace_steps
    assert len({lesson.original.question, lesson.anchor.question, lesson.practice.question}) == 3
    ui.radio(key="page").set_value("Adaptive Practice").run()
    issued = ui.session_state["practice_item"].example
    assert issued.question in ui.latex[0].value
    assert issued.question not in (lesson.original.question, lesson.anchor.question)
    assert not ui.exception
    ui.text_input(key="input_answer").set_value(str(issued.value)).run()
    ui.text_area(key="input_explanation").set_value("I checked the verified transformation.").run()
    next(b for b in ui.button if b.label == "Verify & Save Practice Response ->").click().run()
    assert ui.session_state["reflection"]["outcome"] == "correct"
    ui.radio(key="page").set_value("My Progress").run()
    assert not ui.exception and any(m.value == "100.0%" for m in ui.metric)
    evidence, probes, message = replay_attempt(question, correct)
    assert not any(r.matches_student for r in evidence)
    assert not probes and "matches the verified solution" in message


@pytest.mark.parametrize(
    ("question", "answer", "action"),
    [
        ("2+3*0-(1-1)", "0", "TEACH"),
        ("2/3+1/4", "11/12", "ABSTAIN"),
        ("2/3+1/4", "17", "ABSTAIN"),
        ("integrate sin(x)", "0", "ABSTAIN"),
    ],
)
def test_live_policy(question, answer, action):
    from buglens.pedagogy.diagnostic_adapter import diagnose

    evidence, probes, _ = replay_attempt(question, answer)
    result = diagnose(evidence, probes)
    assert result.decision.action == action
    if action == "PROBE":
        assert result.selected.verified_distinct
        assert len([r for r in evidence if r.matches_student]) == 2
