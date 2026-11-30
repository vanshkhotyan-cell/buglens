from pathlib import Path
import shutil

from experiments import run_final_evaluation as runner
from experiments.final_generator import evaluate
from experiments.final_simulation import study
from experiments.pilot_analysis import analyze
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from buglens.final_evidence import digest, load_bundle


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
    ui = AppTest.from_file(str(runner.ROOT / "app/streamlit_app.py")).run()
    ui.radio(key="page").set_value("Research analytics").run()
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
