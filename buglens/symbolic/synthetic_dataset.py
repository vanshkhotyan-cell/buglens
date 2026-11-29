import json
import random
import hashlib

from pathlib import Path
from collections import defaultdict

from .sampler import generate_verified_candidates


# ==========================================
# CONFIGURATION
# ==========================================

DEFAULT_SEED = 2026

CORRECT_LABEL = "CORRECT"


# ==========================================
# HELPER: BUG ID CONVERSION
# ==========================================

def get_bug_name(bug_id):

    return getattr(bug_id, "value", str(bug_id))


# ==========================================
# TEMPLATE-BASED TRAIN/CALIBRATION SPLIT
# ==========================================

def split_candidates_by_template(
    candidates,
    calibration_fraction=0.20,
    seed=DEFAULT_SEED
):

    if not 0 < calibration_fraction < 1:
        raise ValueError(
            "Calibration fraction must be between 0 and 1"
        )

    if not candidates:
        raise ValueError("No candidates provided")

    # Group template IDs by applicable bug-family signature
    groups = defaultdict(set)
    template_metadata = {}

    for candidate in candidates:

        template_id = candidate.template_id

        family_signature = tuple(sorted(
            get_bug_name(bug)
            for bug in candidate.applicable_families
        ))

        if template_id in template_metadata:

            if template_metadata[template_id] != family_signature:
                raise ValueError(
                    f"Inconsistent families for {template_id}"
                )

        template_metadata[template_id] = family_signature

        groups[family_signature].add(template_id)

    rng = random.Random(seed)

    training_templates = set()
    calibration_templates = set()

    # Hold out complete template IDs
    for family_signature in sorted(groups):

        template_ids = sorted(groups[family_signature])

        shuffled = template_ids.copy()
        rng.shuffle(shuffled)

        # A singleton template stays in training.
        if len(shuffled) < 2:

            training_templates.update(shuffled)
            continue

        calibration_count = max(
            1,
            round(len(shuffled) * calibration_fraction)
        )

        calibration_count = min(
            calibration_count,
            len(shuffled) - 1
        )

        calibration_templates.update(
            shuffled[:calibration_count]
        )

        training_templates.update(
            shuffled[calibration_count:]
        )

    # Final leakage check
    overlap = training_templates & calibration_templates

    if overlap:
        raise RuntimeError(
            f"Template leakage detected: {overlap}"
        )

    training_candidates = []
    calibration_candidates = []

    for candidate in candidates:

        if candidate.template_id in training_templates:
            training_candidates.append(candidate)

        elif candidate.template_id in calibration_templates:
            calibration_candidates.append(candidate)

    return {
        "train": tuple(training_candidates),
        "calibration": tuple(calibration_candidates),
        "train_templates": sorted(training_templates),
        "calibration_templates": sorted(calibration_templates)
    }


# ==========================================
# CREATE CLEAN AND BUG-SLIP EXAMPLES
# ==========================================

def candidate_to_examples(candidate, split):

    candidate_key = (
        candidate.template_id + "|" + candidate.question
    )

    candidate_id = hashlib.sha256(
        candidate_key.encode("utf-8")
    ).hexdigest()[:16]

    applicable_families = [
        get_bug_name(bug)
        for bug in candidate.applicable_families
    ]

    examples = []

    # --------------------------------------
    # CLEAN ANSWER
    # --------------------------------------

    clean_example = {

        "example_id": candidate_id + "_clean",

        "candidate_id": candidate_id,

        "template_id": candidate.template_id,

        "family_split_id": candidate.family_split_id,

        "split": split,

        "question": candidate.question,

        "correct_answer": candidate.correct_answer,

        "student_answer": candidate.correct_answer,

        "label": CORRECT_LABEL,

        "response_type": "clean",

        "bug_id": None,

        "applicable_families": applicable_families

    }

    examples.append(clean_example)

    # --------------------------------------
    # BUG-SLIP ANSWERS
    # --------------------------------------

    for index, (bug_id, faulty_answer) in enumerate(
        candidate.bug_answers
    ):

        bug_name = get_bug_name(bug_id)

        bug_example = {

            "example_id": f"{candidate_id}_bug_{index}",

            "candidate_id": candidate_id,

            "template_id": candidate.template_id,

            "family_split_id": candidate.family_split_id,

            "split": split,

            "question": candidate.question,

            "correct_answer": candidate.correct_answer,

            "student_answer": faulty_answer,

            "label": bug_name,

            "response_type": "bug_slip",

            "bug_id": bug_name,

            "applicable_families": applicable_families

        }

        examples.append(bug_example)

    return examples


# ==========================================
# BUILD COMPLETE SYNTHETIC CORPORA
# ==========================================

def build_synthetic_corpora(
    candidates,
    calibration_fraction=0.20,
    seed=DEFAULT_SEED
):

    split_result = split_candidates_by_template(
        candidates,
        calibration_fraction,
        seed
    )

    corpora = {

        "train_clean": [],

        "train_bug_slip": [],

        "calibration_clean": [],

        "calibration_bug_slip": []

    }

    for split_name in ("train", "calibration"):

        for candidate in split_result[split_name]:

            examples = candidate_to_examples(
                candidate,
                split_name
            )

            for example in examples:

                if example["response_type"] == "clean":

                    corpora[f"{split_name}_clean"].append(
                        example
                    )

                else:

                    corpora[f"{split_name}_bug_slip"].append(
                        example
                    )

    manifest = {

        "seed": seed,

        "requested_calibration_fraction": calibration_fraction,

"actual_calibration_candidate_fraction": (
    len(split_result["calibration"]) / len(candidates)
),

        "total_candidates": len(candidates),

        "training_candidates": len(
            split_result["train"]
        ),

        "calibration_candidates": len(
            split_result["calibration"]
        ),

        "training_templates": split_result["train_templates"],

        "calibration_templates": split_result[
            "calibration_templates"
        ],

        "template_overlap": False,

        "clean_training_examples": len(
            corpora["train_clean"]
        ),

        "bug_slip_training_examples": len(
            corpora["train_bug_slip"]
        ),

        "clean_calibration_examples": len(
            corpora["calibration_clean"]
        ),

        "bug_slip_calibration_examples": len(
            corpora["calibration_bug_slip"]
        )

    }

    return corpora, manifest


# ==========================================
# SAVE JSONL FILES
# ==========================================

def save_jsonl(records, file_path):

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with file_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True
                ) + "\n"
            )


# ==========================================
# EXPORT DATASET
# ==========================================

def export_synthetic_corpora(
    corpora,
    manifest,
    output_dir="data/synthetic_symbolic"
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, records in corpora.items():

        save_jsonl(
            records,
            output_dir / f"{name}.jsonl"
        )

    manifest_path = output_dir / "manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return output_dir


# ==========================================
# COMPLETE DATASET GENERATION PIPELINE
# ==========================================

def generate_synthetic_dataset(
    target_candidates=30,
    seed=DEFAULT_SEED,
    max_attempts=1200,
    calibration_fraction=0.20,
    output_dir="data/synthetic_symbolic"
):

    print("\nSYNTHETIC DATASET GENERATION\n")

    candidates = generate_verified_candidates(
        target_count=target_candidates,
        seed=seed,
        max_attempts=max_attempts
    )

    print(
        "Verified Candidates:",
        len(candidates)
    )

    if not candidates:

        raise RuntimeError(
            "No verified candidates generated"
        )

    corpora, manifest = build_synthetic_corpora(
        candidates,
        calibration_fraction,
        seed
    )

    output_path = export_synthetic_corpora(
        corpora,
        manifest,
        output_dir
    )

    print("\nDATASET SUMMARY")

    for name, records in corpora.items():

        print(f"{name}: {len(records)} examples")

    print("\nTraining Candidates:",
          manifest["training_candidates"])

    print("Calibration Candidates:",
          manifest["calibration_candidates"])

    print("\nTraining Templates:",
          len(manifest["training_templates"]))

    print("Calibration Templates:",
          len(manifest["calibration_templates"]))

    print("\nDataset saved at:", output_path)

    return corpora, manifest