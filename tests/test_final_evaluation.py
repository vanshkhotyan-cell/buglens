from pathlib import Path
import shutil

from experiments import run_final_evaluation as runner
from experiments.final_generator import evaluate
from experiments.final_simulation import study
from experiments.pilot_analysis import analyze
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from buglens.final_evidence import (
    PROVENANCE_DEMO,
    PROVENANCE_LIVE,
    PROVENANCE_SIMULATED,
    annotate_live_student_metrics,
    digest,
    evaluate_target,
    format_ci,
    load_bundle,
    wilson_ci,
)
from buglens.pedagogy.bkt_tracer import MisconceptionTracer


def test_seeded_generator_and_policy():
    a, b = (evaluate(3, 21).drop(columns="mean_ms") for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 30 and a.requests.sum() == 90
    assert (a.issued + a.unavailable == a.requests).all()
    assert (a.correct == a.issued).all() and (a.target == a.rivals_excluded).all()
    assert runner.policy_cases().passed.all()


def test_matched_sampling_and_reproducible_report(tmp_path, monkeypatch):
    original = runner.ROOT / "reports/simulation"
    before = {p.name: digest(p) for p in original.iterdir() if p.is_file()}
    cfg = {
        **runner.CONFIG,
        "seeds": [41],
        "cohort": 4,
        "scenarios": {"baseline": {}},
        "requests_per_cell": 2,
    }
    monkeypatch.setattr(runner, "CONFIG", cfg)
    monkeypatch.setattr(runner, "OUT", tmp_path)
    runner.run()
    groups, contrasts = study(cfg)
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "simulation.csv"), groups, check_dtype=False
    )
    assert len(set(groups.pre_mean)) == 1
    fixed = contrasts[contrasts.comparison == "adaptive - fixed"]
    assert (fixed[["difference", "lo", "hi"]] == 0).all().all()
    assert "60 seeded requests" in (tmp_path / "report.md").read_text()
    assert before == {p.name: digest(p) for p in original.iterdir() if p.is_file()}
    for filename in ("generator", "policy", "simulation", "sensitivity"):
        assert not {"learner", "identity", "answer", "email", "session_id"} & set(
            pd.read_csv(tmp_path / (filename + ".csv")).columns
        )
    load_bundle(tmp_path)


@pytest.mark.parametrize(
    "bad",
    [
        {"name": ["a"], "post": [0.2]},
        {"pre": [1.1], "post": [0]},
        {"pre": ["unknown"], "post": [0]},
    ],
)
def test_invalid_pilot(bad):
    with pytest.raises(ValueError):
        analyze(pd.DataFrame(bad))


def test_paired_bootstrap():
    data = pd.DataFrame({"pre": [0.25, 0.5, None], "post": [0.5, 0.75, 1]})
    assert analyze(data) == {
        "rows": 3,
        "complete": 2,
        "incomplete": 1,
        "mean_change": 0.25,
        "ci95": [0.25, 0.25],
    }
    assert analyze(data.iloc[:0])["mean_change"] is None


def test_bundle_and_dashboard(tmp_path, monkeypatch):
    with pytest.raises(OSError):
        load_bundle(tmp_path)
    shutil.copytree(runner.OUT, tmp_path, dirs_exist_ok=True)
    (tmp_path / "policy.csv").write_text("broken")
    with pytest.raises(ValueError):
        load_bundle(tmp_path)
    ui = AppTest.from_file(str(runner.ROOT / "app/streamlit_app.py"), default_timeout=15).run()
    ui.radio(key="page").set_value("Research Analytics").run()
    next(r for r in ui.radio if r.label == "Research study").set_value(
        "Final engineering evaluation"
    ).run()
    assert not ui.exception and len(ui.dataframe[1].value) == 30
    assert len(ui.get("download_button")) == 5
    original = Path.read_text

    def missing(self, *args, **kwargs):
        if self.name == "manifest.json":
            return "not json"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", missing)
    ui.run()
    assert not ui.exception and "unavailable" in ui.info[0].value


def test_provenance_helpers_and_wilson_ci():
    lo, hi = wilson_ci(18, 27)
    assert 0.47 < lo < 0.50 and 0.80 < hi < 0.83
    assert wilson_ci(0, 0) is None
    assert format_ci((0.1, 0.2), percent=True) == "[10.0%, 20.0%]"
    assert evaluate_target(0.95, 0.90, op=">=") is True
    assert evaluate_target(0.5269, 0.60, op=">=") is False

    live = annotate_live_student_metrics(
        [{"kind": "practice", "evidence": "correct"} for _ in range(5)]
    )
    assert len(live) == 1
    assert live[0].provenance == PROVENANCE_LIVE
    assert live[0].status_label == "Met"
    assert "n = 5" in live[0].n_label


def test_research_analytics_provenance_and_live_telemetry(tmp_path, monkeypatch):
    db_path = tmp_path / "live.db"
    db = MisconceptionTracer(db_path)
    learner = db.create_learner()
    db.start_session(learner, "s1")
    for idx in range(5):
        db.observe(learner, "s1", "fraction_add", f"q{idx}", "correct", kind="practice")

    monkeypatch.setenv("BUGLENS_LEARNER_DB", str(db_path))
    ui = AppTest.from_file(str(runner.ROOT / "app/streamlit_app.py"), default_timeout=15).run()
    ui.radio(key="page").set_value("Overview").run()
    ui.text_input(key="resume_learner_id").set_value(learner).run()
    next(b for b in ui.button if b.label == "Resume profile").click().run()

    ui.radio(key="page").set_value("Research Analytics").run()
    assert not ui.exception
    md_text = "\n".join(m.value for m in ui.markdown)
    assert PROVENANCE_LIVE in md_text
    assert PROVENANCE_DEMO in md_text
    assert PROVENANCE_SIMULATED in md_text
    assert "Met" in md_text and "Not met" in md_text
    captions = "\n".join(c.value for c in ui.caption)
    assert "95% CI" in captions and "Target" in captions
    assert any("n = 5 attempts" in c.value for c in ui.caption)
    assert any(m.label == "Live Practice Accuracy" and m.value == "100.0%" for m in ui.metric)

    study_radio = next(r for r in ui.radio if r.label == "Research study")
    study_radio.set_value("Final engineering evaluation").run()
    assert not ui.exception
    assert any("Policy Contract Checks" in m.label for m in ui.metric)
    assert any(PROVENANCE_DEMO in str(t.value) for t in ui.table)

    study_radio = next(r for r in ui.radio if r.label == "Research study")
    study_radio.set_value("LLM Hallucination Trap").run()
    assert not ui.exception
    assert any(m.label == "Benchmark Macro-F1" and m.value == "0.527" for m in ui.metric)
    assert any("0.6471" in str(m.value) for m in ui.metric) is False
    trap_md = "\n".join(m.value for m in ui.markdown)
    assert "Met" in trap_md and "Not met" in trap_md

    ui.radio(key="ui_theme").set_value("Light").run()
    assert not ui.exception
    assert PROVENANCE_LIVE in "\n".join(m.value for m in ui.markdown)
