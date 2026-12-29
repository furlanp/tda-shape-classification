"""test_rotation.py: do the classifiers still recognise shapes that were rotated and moved? (step 4 of the brief)

Trains on the normal clouds in datasets/ and tests twice: on the normal test clouds, and on the same clouds
after a random rotation, a random shift and a random change of size.

Run:     python src/make_datasets.py
         python src/test_rotation.py
Output:  stress_results/rotation.csv
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from classifiers import CLASSIFIERS
from compare_sizes import METHODS
from features import FEATURES
from helpers import fit_predict, load_dataset, write_csv
from make_datasets import normalize
from persistence import DiagramCache

ROOT = Path(__file__).resolve().parent.parent
CHECK = ["d2", "stats", "curves", "silh", "images", "stats + ball", "curves + ball", "silh + ball", "images + ball"]


def move(points, rng):
    """Random rotation, size and position. Then normalized, like every cloud before it is classified."""
    rotated = Rotation.random(random_state=rng).apply(points)
    moved = rng.uniform(0.2, 5) * rotated + rng.uniform(-10, 10, 3)
    return normalize(moved).astype(np.float32)


if __name__ == "__main__":
    train, test = (load_dataset(ROOT / "datasets" / f"{s}.npz") for s in ("train", "test"))
    rng = np.random.default_rng(0)
    moved = [move(x, rng) for x in test.X]
    diagrams = DiagramCache(ROOT / "cache" / "diagrams")

    rows = []
    for name in CHECK:
        method, feat_args = METHODS[name]
        extractor = FEATURES[method](diagrams, **feat_args).fit(train.X)
        x_train, x_test, x_moved = (extractor.transform(clouds) for clouds in (train.X, test.X, moved))
        for clf in CLASSIFIERS:
            normal, after = (fit_predict(clf, x_train, train.y, x, {}) for x in (x_test, x_moved))
            rows.append({
                "features": name,
                "classifier": clf,
                "test clouds": len(test.y),
                "wrong, normal": int((normal != test.y).sum()),
                "wrong, rotated and moved": int((after != test.y).sum()),
                "answers that changed": int((normal != after).sum()),
            })
            print(*rows[-1].values(), sep="   ", flush=True)
        write_csv(ROOT / "stress_results" / "rotation.csv", rows)
