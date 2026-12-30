"""test_unseen_shapes.py: what do the classifiers really learn?

1. Homology of an unseen shape: one shape is left out of training, then the homology of its test clouds is predicted.
2. Control for ball removal: statistics alone, statistics + number of points left after each ball, real ball removal.

Run:     python src/make_datasets.py
         python src/test_unseen_shapes.py
Output:  stress_results/unseen_shapes.csv
"""

from pathlib import Path

import numpy as np

from compare_sizes import METHODS
from features import FEATURES
from helpers import fit_predict, load_dataset, write_csv
from persistence import DiagramCache

ROOT = Path(__file__).resolve().parent.parent
UNSEEN = ["d2", "stats", "curves", "silh", "images", "stats + ball", "curves + ball", "silh + ball", "images + ball"]

if __name__ == "__main__":
    train, test = (load_dataset(ROOT / "datasets" / f"{s}.npz") for s in ("train", "test"))
    diagrams = DiagramCache(ROOT / "cache" / "diagrams")
    rows = []

    def add(test_name, features, wrong, details=""):
        rows.append({"test": test_name, "features": features, "wrong": int(wrong), "test clouds": len(test.y),
                     "right %": round(100 * (1 - wrong / len(test.y)), 1), "worst shapes": details})
        print(*rows[-1].values(), sep="   ", flush=True)
        write_csv(ROOT / "stress_results" / "unseen_shapes.csv", rows)

    for name in ["stats", "stats_counts", "stats + ball"]:
        method, feat_args = METHODS.get(name, (name, {}))
        extractor = FEATURES[method](diagrams, **feat_args).fit(train.X)
        pred = fit_predict("rf", extractor.transform(train.X), train.y, extractor.transform(test.X), {})
        add("shape", name, (pred != test.y).sum())

    for name in UNSEEN:
        method, feat_args = METHODS[name]
        extractor = FEATURES[method](diagrams, **feat_args).fit(train.X)
        x_train, x_test = extractor.transform(train.X), extractor.transform(test.X)
        wrong = {}
        for label, shape in enumerate(train.classes):
            keep, ask = train.y != label, test.y == label
            pred = fit_predict("rf", x_train[keep], train.y_homology[keep], x_test[ask], {})
            wrong[str(shape)] = int((pred != test.y_homology[ask]).sum())
        worst = ", ".join(f"{s} {w}" for s, w in sorted(wrong.items(), key=lambda x: -x[1]) if w)
        add("homology of an unseen shape", name, sum(wrong.values()), worst)
