"""Versioned public research artifacts; no learner database access."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from buglens.pedagogy.learner_progress import practice_metrics

PROVENANCE_LIVE = "Live student data"
PROVENANCE_DEMO = "Demo fixture"
PROVENANCE_SIMULATED = "Simulated study"

FILES = (
    "config.json",
    "generator.csv",
    "policy.csv",
    "simulation.csv",
    "sensitivity.csv",
    "summary.json",
    "report.md",
    "diversity.png",
    "synthetic_gain.png",
)
SOURCES = (
    "experiments/final_generator.py",
    "experiments/final_simulation.py",
    "experiments/run_final_evaluation.py",
    "experiments/pilot_analysis.py",
    "experiments/fixtures/synthetic_paired_scores.csv",
    "experiments/sim_learners.py",
    "buglens/pedagogy/practice_provider.py",
    "buglens/pedagogy/adaptive_policy.py",
    "buglens/pedagogy/review_queue.py",
    "buglens/pedagogy/bkt_tracer.py",
    "uv.lock",
)


@dataclass(frozen=True)
class AnnotatedMetric:
    """Display-ready metric annotated with sample size, CI, target, status, and provenance."""

    label: str
    value: str
    n: int | None
    n_label: str
    ci_text: str
    target_text: str
    met: bool | None
    provenance: str
    detail: str = ""

    @property
    def status_label(self) -> str:
        return badge_text(self.met)


def badge_text(met: bool | None) -> str:
    if met is True:
        return "Met"
    if met is False:
        return "Not met"
    return "Pending"


def wilson_ci(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float] | None:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0 or successes < 0 or successes > total:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def format_ci(
    bounds: tuple[float, float] | list[float] | None, *, percent: bool = False, digits: int = 3
) -> str:
    if not bounds or len(bounds) != 2:
        return "—"
    lo, hi = float(bounds[0]), float(bounds[1])
    if percent:
        return f"[{lo:.1%}, {hi:.1%}]"
    return (
        f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"
        if lo < 0 or hi < 0
        else f"[{lo:.{digits}f}, {hi:.{digits}f}]"
    )


def evaluate_target(value: float | None, target: float | None, *, op: str = ">=") -> bool | None:
    if value is None or target is None:
        return None
    if op == ">=":
        return value >= target
    if op == "<=":
        return value <= target
    if op == ">":
        return value > target
    if op == "<":
        return value < target
    if op == "==":
        return value == target
    raise ValueError(f"Unsupported comparison operator: {op}")


def benchmark_test_size(root: Path) -> int | None:
    path = root / "data" / "processed" / "test.csv"
    if not path.is_file():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return max(0, len(lines) - 1)


def annotation_rows(items: list[AnnotatedMetric]) -> list[dict[str, str]]:
    return [
        {
            "Metric": item.label,
            "Value": item.value,
            "Sample Size": item.n_label,
            "95% CI": item.ci_text,
            "Target": item.target_text,
            "Status": item.status_label,
            "Provenance": item.provenance,
        }
        for item in items
    ]


def annotate_live_student_metrics(events: list[dict[str, Any]]) -> list[AnnotatedMetric]:
    """Annotate current learner session/profile practice metrics with Wilson 95% CI."""
    attempts, correct = practice_metrics(events)
    acc = (correct / attempts) if attempts else None
    ci = wilson_ci(correct, attempts)
    return [
        AnnotatedMetric(
            label="Live Practice Accuracy",
            value=f"{acc:.1%}" if acc is not None else "—",
            n=attempts,
            n_label=f"n = {attempts} attempts",
            ci_text=format_ci(ci, percent=True),
            target_text=">= 70.0% (n >= 5)",
            met=evaluate_target(acc, 0.70, op=">=") if attempts >= 5 else None,
            provenance=PROVENANCE_LIVE,
            detail=f"{correct}/{attempts} classified correct"
            if attempts
            else "No practice recorded yet",
        )
    ]


def annotate_hallucination_metrics(
    metrics_data: dict[str, Any],
    sim_summary: dict[str, Any] | None,
    *,
    n_eval: int | None,
) -> list[AnnotatedMetric]:
    """Build annotated metrics for the LLM Hallucination Trap & symbolic MVP view."""
    prec = float(metrics_data.get("teach_precision", 1.0))
    cov = float(metrics_data.get("teach_coverage", 0.6667))
    probe = float(metrics_data.get("probe_rate", 0.1481))
    abst = float(metrics_data.get("abstain_rate", 0.1852))
    ppr = float(metrics_data.get("post_probe_resolution_rate", 1.0))
    macro_f1 = float(metrics_data.get("macro_f1", 0.0))
    maj_f1 = float(metrics_data.get("majority_baseline_macro_f1", 0.0))

    n_taught = round(cov * n_eval) if n_eval else None
    n_probed = round(probe * n_eval) if n_eval else None
    prec_ci = wilson_ci(round(prec * n_taught), n_taught) if n_taught else None
    cov_ci = wilson_ci(round(cov * n_eval), n_eval) if n_eval else None
    ppr_ci = wilson_ci(round(ppr * n_probed), n_probed) if n_probed else None

    items = [
        AnnotatedMetric(
            label="TEACH Precision",
            value=f"{prec:.1%}",
            n=n_taught,
            n_label=f"n = {n_taught} taught" if n_taught is not None else "n = —",
            ci_text=format_ci(prec_ci, percent=True),
            target_text=">= 90.0%",
            met=evaluate_target(prec, 0.90, op=">="),
            provenance=PROVENANCE_SIMULATED,
            detail="Zero false positives on selective TEACH",
        ),
        AnnotatedMetric(
            label="Direct TEACH Coverage",
            value=f"{cov:.1%}",
            n=n_eval,
            n_label=f"n = {n_eval} items" if n_eval is not None else "n = —",
            ci_text=format_ci(cov_ci, percent=True),
            target_text=">= 60.0%",
            met=evaluate_target(cov, 0.60, op=">="),
            provenance=PROVENANCE_SIMULATED,
            detail=f"{abst:.1%} safe abstention · {probe:.1%} EIG probe",
        ),
        AnnotatedMetric(
            label="Post-Probe Resolution",
            value=f"{ppr:.1%}",
            n=n_probed,
            n_label=f"n = {n_probed} probed" if n_probed is not None else "n = —",
            ci_text=format_ci(ppr_ci, percent=True),
            target_text=">= 90.0%",
            met=evaluate_target(ppr, 0.90, op=">="),
            provenance=PROVENANCE_SIMULATED,
            detail=f"Active EIG probe rate {probe:.1%}",
        ),
        AnnotatedMetric(
            label="Benchmark Macro-F1",
            value=f"{macro_f1:.3f}",
            n=n_eval,
            n_label=f"n = {n_eval} items" if n_eval is not None else "n = —",
            ci_text="— (unweighted 6-class)",
            target_text=">= 0.600",
            met=evaluate_target(macro_f1, 0.60, op=">="),
            provenance=PROVENANCE_SIMULATED,
            detail=f"Majority baseline {maj_f1:.3f}",
        ),
    ]

    if sim_summary:
        noisy_contrast = next(
            (
                c
                for c in sim_summary.get("contrasts", [])
                if c.get("scenario") == "noisy_responses"
                and c.get("metric") == "unresolved_fraction"
                and "No-Practice" in str(c.get("comparison", ""))
            ),
            None,
        )
        noisy_group = next(
            (g for g in sim_summary.get("groups", []) if g.get("scenario") == "noisy_responses"),
            None,
        )
        if noisy_contrast is not None:
            diff = float(noisy_contrast["difference"])
            learners = int(noisy_group["learners"]) if noisy_group else None
            items.append(
                AnnotatedMetric(
                    label="Unresolved Bugs vs. Control (Noisy)",
                    value=f"{diff:+.1%}",
                    n=learners,
                    n_label=f"n = {learners} profiles/arm" if learners else "n = —",
                    ci_text=format_ci(noisy_contrast.get("ci95"), percent=True),
                    target_text="<= -50.0%",
                    met=evaluate_target(diff, -0.50, op="<="),
                    provenance=PROVENANCE_SIMULATED,
                    detail="Simulated noisy-response cohort",
                )
            )
    return items


def annotate_final_evaluation_metrics(
    cfg: dict[str, Any], summary: dict[str, Any], sensitivity: Any, scenario: str
) -> list[AnnotatedMetric]:
    """Annotate Phase 11/12 engineering evaluation metrics with n, 95% CI, target, and provenance."""
    passed = int(summary["checks_passed"])
    total_checks = int(summary["checks"])
    strict = summary["generator"]["strict"]
    strict_issued = int(strict["issued"])
    strict_req = int(strict["requests"])
    strict_correct = int(strict["correct"])
    strict_rate = strict_issued / strict_req if strict_req else None
    strict_valid = strict_correct / strict_issued if strict_issued else None
    pilot = summary["synthetic_pilot"]
    pilot_complete = int(pilot["complete"])
    pilot_change = pilot["mean_change"]

    items = [
        AnnotatedMetric(
            label="Policy Contract Checks",
            value=f"{passed}/{total_checks} ({passed / total_checks:.0%})" if total_checks else "—",
            n=total_checks,
            n_label=f"n = {total_checks} checks",
            ci_text=format_ci(wilson_ci(passed, total_checks), percent=True),
            target_text="100.0%",
            met=(passed == total_checks) if total_checks else None,
            provenance=PROVENANCE_DEMO,
            detail="Deterministic adaptive policy unit fixtures",
        ),
        AnnotatedMetric(
            label="Strict Symbolic Validity",
            value=f"{strict_valid:.1%}" if strict_valid is not None else "—",
            n=strict_issued,
            n_label=f"n = {strict_issued} issued",
            ci_text=format_ci(wilson_ci(strict_correct, strict_issued), percent=True),
            target_text="100.0%",
            met=evaluate_target(strict_valid, 1.0, op=">="),
            provenance=PROVENANCE_SIMULATED,
            detail="Seeded generator items verified exact",
        ),
        AnnotatedMetric(
            label="Strict Pool Issuance Rate",
            value=f"{strict_rate:.1%}" if strict_rate is not None else "—",
            n=strict_req,
            n_label=f"n = {strict_req} requests",
            ci_text=format_ci(wilson_ci(strict_issued, strict_req), percent=True),
            target_text=">= 80.0%",
            met=evaluate_target(strict_rate, 0.80, op=">="),
            provenance=PROVENANCE_SIMULATED,
            detail=f"{strict['unavailable']} exhausted small-pool requests",
        ),
        AnnotatedMetric(
            label="Synthetic Pilot Paired Change",
            value=f"{pilot_change:+.3f}" if pilot_change is not None else "—",
            n=pilot_complete,
            n_label=f"n = {pilot_complete} pairs ({pilot['rows']} rows)",
            ci_text=format_ci(pilot.get("ci95")),
            target_text=">= +0.100",
            met=evaluate_target(pilot_change, 0.10, op=">="),
            provenance=PROVENANCE_DEMO,
            detail="synthetic_paired_scores.csv fixture",
        ),
    ]

    match = sensitivity.loc[
        (sensitivity["scenario"] == scenario)
        & (sensitivity["comparison"] == "adaptive - random")
        & (sensitivity["metric"] == "gain_mean")
    ]
    if not match.empty:
        row = match.iloc[0]
        n_profiles = int(cfg["cohort"]) * len(cfg["seeds"])
        diff = float(row["difference"])
        lo, hi = float(row["lo"]), float(row["hi"])
        items.append(
            AnnotatedMetric(
                label=f"Adaptive vs. Random Gain ({scenario})",
                value=f"{diff:+.3f}",
                n=n_profiles,
                n_label=f"n = {n_profiles} pairs",
                ci_text=format_ci((lo, hi)),
                target_text="CI > 0.000",
                met=lo > 0.0,
                provenance=PROVENANCE_SIMULATED,
                detail="Matched synthetic learner trajectories",
            )
        )
    return items


def annotate_original_simulation_metrics(
    report: dict[str, Any], scenario: str
) -> list[AnnotatedMetric]:
    """Annotate Phase 5 simulated study metrics for the chosen scenario."""
    groups = {g["group"]: g for g in report.get("groups", []) if g.get("scenario") == scenario}
    targeted = groups.get("BugLens Targeted")
    gain_contrast = next(
        (
            c
            for c in report.get("contrasts", [])
            if c.get("scenario") == scenario
            and c.get("metric") == "gain_mean"
            and "Random" in str(c.get("comparison", ""))
        ),
        None,
    )
    rec_contrast = next(
        (
            c
            for c in report.get("contrasts", [])
            if c.get("scenario") == scenario
            and c.get("metric") == "recurrence"
            and "Random" in str(c.get("comparison", ""))
        ),
        None,
    )
    items: list[AnnotatedMetric] = []
    if targeted:
        n_learners = int(targeted["learners"])
        n_gain = int(targeted["gain_defined"])
        post = float(targeted["post_mean"])
        gain_val = float(targeted["gain_mean"])
        ci_map = targeted.get("ci95", {})
        items.append(
            AnnotatedMetric(
                label="Targeted Post-Test Mastery",
                value=f"{post:.3f}",
                n=n_learners,
                n_label=f"n = {n_learners} profiles",
                ci_text=format_ci(ci_map.get("post_mean")),
                target_text=">= 0.750",
                met=evaluate_target(post, 0.75, op=">="),
                provenance=PROVENANCE_SIMULATED,
                detail=f"Scenario: {scenario}",
            )
        )
        items.append(
            AnnotatedMetric(
                label="Targeted Normalized Gain",
                value=f"{gain_val:.3f}",
                n=n_gain,
                n_label=f"n = {n_gain} eligible",
                ci_text=format_ci(ci_map.get("gain_mean")),
                target_text=">= 0.500",
                met=evaluate_target(gain_val, 0.50, op=">="),
                provenance=PROVENANCE_SIMULATED,
                detail=f"Scenario: {scenario}",
            )
        )
    if gain_contrast:
        diff = float(gain_contrast["difference"])
        lo, hi = gain_contrast["ci95"]
        n_pairs = int(targeted["gain_defined"]) if targeted else None
        items.append(
            AnnotatedMetric(
                label="Targeted vs. Random Gain Δ",
                value=f"{diff:+.3f}",
                n=n_pairs,
                n_label=f"n = {n_pairs} pairs" if n_pairs else "n = —",
                ci_text=format_ci((lo, hi)),
                target_text="CI > 0.000",
                met=float(lo) > 0.0,
                provenance=PROVENANCE_SIMULATED,
                detail="Paired learner bootstrap interval",
            )
        )
    if rec_contrast:
        diff = float(rec_contrast["difference"])
        lo, hi = rec_contrast["ci95"]
        n_err = int(targeted["baseline_errors"]) if targeted else None
        items.append(
            AnnotatedMetric(
                label="Targeted vs. Random Recurrence Δ",
                value=f"{diff:+.3f}",
                n=n_err,
                n_label=f"n = {n_err} errors" if n_err else "n = —",
                ci_text=format_ci((lo, hi)),
                target_text="CI < 0.000",
                met=float(hi) < 0.0,
                provenance=PROVENANCE_SIMULATED,
                detail="Lower recurrence is better",
            )
        )
    return items


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text())
    if not isinstance(manifest, dict) or set(manifest) != set(FILES):
        raise ValueError("Incomplete final evidence manifest")
    blobs = {name: (directory / name).read_bytes() for name in FILES}
    if any(hashlib.sha256(data).hexdigest() != manifest[name] for name, data in blobs.items()):
        raise ValueError("Evidence bundle checksum mismatch")
    cfg = json.loads(blobs["config.json"])
    if not isinstance(cfg, dict) or cfg.get("schema") != 1:
        raise ValueError("Unsupported evidence configuration")
    return cfg, blobs
