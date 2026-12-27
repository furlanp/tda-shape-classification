"""Small experiment testing Alpha vs. Rips complexes for shape classification task."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from helpers import extract_features, fit_predict, load_dataset, write_csv
from persistence import COMPLEX_TYPES, DiagramCache

UNCUT = ("stats", "curves", "images", "silh")


def compare(train, test, pool, params):
    scores = []

    for complex_type in COMPLEX_TYPES:
        diagrams = DiagramCache(None, complex_type)  # memory only
        diagrams.precompute([*train.X, *test.X], pool)

        for method in UNCUT:
            feat_args = params.get(method, {})
            feat_train, feat_test = extract_features(method, train.X, test.X, diagrams, feat_args)
            pred = fit_predict("rf", feat_train, train.y, feat_test, {})
            scores.append(
                {
                    "complex_type": complex_type,
                    "method": method,
                    "n_test": len(test.X),
                    "n_correct": (test.y == pred).sum(),
                }
            )

    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 200])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exp_dir", type=str, default="comparison/filtrations")
    parser.add_argument("--params", type=str, default=None, help="Path to a .json with params.")
    args = parser.parse_args()

    out_dir = Path(args.exp_dir) / datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    params = json.loads(Path(args.params).read_text()) if args.params else {}

    all_scores = []

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for n in sorted(set(args.sizes)):
            ds_dir = out_dir / f"datasets_{n}"
            subprocess.run(
                [sys.executable, "src/make_datasets.py", "--out_dir", str(ds_dir), "--n_points", str(n), "--seed", str(args.seed)],
                check=True,
            )

            train, test = [load_dataset(ds_dir / f"{s}.npz") for s in ("train", "test")]

            all_scores.extend(compare(train, test, pool, params))

    write_csv(out_dir / "all_scores.csv", all_scores)
