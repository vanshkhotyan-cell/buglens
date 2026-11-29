import json

from pathlib import Path

from buglens.symbolic.sampler import (
    generate_verified_candidates
)

from buglens.symbolic.synthetic_dataset import (
    build_synthetic_corpora,
    export_synthetic_corpora
)


def test_synthetic_dataset(tmp_path):

    print("\nSYNTHETIC DATASET TESTING\n")

    candidates = generate_verified_candidates(
        target_count=30,
        seed=2026
    )

    assert len(candidates) == 30

    print("PASS: 30 verified candidates generated")

    corpora, manifest = build_synthetic_corpora(
        candidates,
        calibration_fraction=0.20,
        seed=2026
    )

    train_templates = set(
        manifest["training_templates"]
    )

    calibration_templates = set(
        manifest["calibration_templates"]
    )

    assert not (
        train_templates & calibration_templates
    )

    print("PASS: No template leakage")

    assert len(corpora["train_clean"]) > 0

    assert len(corpora["train_bug_slip"]) > 0

    print("PASS: Training clean and bug-slip data generated")

    assert len(corpora["calibration_clean"]) > 0

    assert len(corpora["calibration_bug_slip"]) > 0

    print("PASS: Calibration clean and bug-slip data generated")

    for example in corpora["train_clean"]:

        assert example["label"] == "CORRECT"

        assert example["response_type"] == "clean"

    for example in corpora["train_bug_slip"]:

        assert example["label"] != "CORRECT"

        assert example["response_type"] == "bug_slip"

    print("PASS: Dataset labels validated")

    output_path = export_synthetic_corpora(
        corpora,
        manifest,
        tmp_path / "synthetic"
    )

    expected_files = [
        "train_clean.jsonl",
        "train_bug_slip.jsonl",
        "calibration_clean.jsonl",
        "calibration_bug_slip.jsonl",
        "manifest.json"
    ]

    for filename in expected_files:

        assert (output_path / filename).exists()

    print("PASS: All five dataset files exported")

    # Verify JSONL can be read
    with open(
        output_path / "train_clean.jsonl",
        encoding="utf-8"
    ) as file:

        rows = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    assert len(rows) == len(corpora["train_clean"])

    print("PASS: JSONL readability verified")

    print("\nALL SYNTHETIC DATASET TESTS PASSED")


if __name__ == "__main__":

    test_synthetic_dataset(
        Path("temp_synthetic_test")
    )