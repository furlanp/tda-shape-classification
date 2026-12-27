"""compare_features.py: one table with all feature methods from features.py, without and with ball removal.

Uses the same settings as run_pipeline.py and the clouds in datasets/ (500 points).

Run:     python src/make_datasets.py
         python src/compare_features.py          (15-20 minutes the first time, later faster because of the cache)
Output:  stress_results/compare_features.csv     (picture: python src/ball_plot.py)
"""
import csv
import sys
from pathlib import Path

from classifiers import CLASSIFIERS
from features import FEATURES
from helpers import load_dataset
from persistence import DiagramCache
from run_pipeline import parse_args

OUT = Path(__file__).resolve().parent.parent / "stress_results"

# (--method, --inner).  "radial" = ball removal, --inner = which features are computed after it
METHODS = [("d2", None), ("radial_hist", None), ("stats_counts", None),
           ("stats", None), ("curves", None), ("silh", None), ("images", None),
           ("radial", "stats"), ("radial", "curves"), ("radial", "silh"), ("radial", "images")]

if __name__ == "__main__":
    sys.argv = sys.argv[:1]
    args = parse_args()                                 # the default settings of run_pipeline.py
    train, test = load_dataset(args.data_dir / "train.npz"), load_dataset(args.data_dir / "test.npz")
    diagrams = DiagramCache(args.cache_dir, args.complex_type, args.max_edge_length)
    OUT.mkdir(exist_ok=True)

    with open(OUT / "compare_features.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["features", "ball removal", "shape wrong", "homology wrong", "test clouds"])
        for method, inner in METHODS:
            args.inner = inner
            extractor = FEATURES[method](args, diagrams).fit(train.X)
            x_train, x_test = extractor.transform(train.X), extractor.transform(test.X)
            wrong = []
            for y_train, y_test in ((train.y, test.y), (train.y_homology, test.y_homology)):
                model = CLASSIFIERS["rf"]().fit(x_train, y_train)
                wrong.append(int((model.predict(x_test) != y_test).sum()))
            w.writerow([inner or method, "yes" if inner else "no", *wrong, len(test.y)])
            f.flush()
            print(f"{method:14s}{inner or '':8s}shape wrong: {wrong[0]:4d}   homology wrong: {wrong[1]:4d}   of {len(test.y)}", flush=True)
