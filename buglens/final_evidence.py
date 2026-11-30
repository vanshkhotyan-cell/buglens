"""Versioned public research artifacts; no learner database access."""

import hashlib
import json
from pathlib import Path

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
