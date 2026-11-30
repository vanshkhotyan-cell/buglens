"""Offline complete-pair analysis. Each anonymous row is one matched pre/post score pair."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def analyze(frame, seed=721):
    if list(frame.columns) != ["pre", "post"]:
        raise ValueError("Expected exactly pre,post with one pair per row")
    scores = frame.apply(pd.to_numeric, errors="raise")
    if ((scores < 0) | (scores > 1)).any().any():
        raise ValueError("Scores must be proportions between zero and one")
    pairs = scores.dropna()
    differences = (pairs.post - pairs.pre).to_numpy()
    ci = None
    if len(differences) >= 2:
        samples = np.random.default_rng(seed).choice(differences, (2000, len(differences)))
        ci = np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist()
    return {
        "rows": len(frame),
        "complete": len(pairs),
        "incomplete": len(frame) - len(pairs),
        "mean_change": float(differences.mean()) if len(pairs) else None,
        "ci95": ci,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    print(analyze(pd.read_csv(parser.parse_args().csv, keep_default_na=False, na_values=[""])))
