"""compare_sizes.py: every method against every classifier, on exactly the same point clouds.

For every number of points in --sizes it makes one training set and one test set, and all methods get those.
The two methods without training (betti_rule, dictionary) get only the test clouds, the same ones.

Run:     python src/compare_sizes.py                                  (all methods, 500 and 1000 points)
         python src/compare_sizes.py --sizes 500 1000 2500 --classifiers rf svm
         python src/compare_sizes.py --methods stats "stats + ball" story
         python src/compare_sizes.py --sizes 5000 --append            (add one more size to the saved table)
         python src/compare_sizes.py --plot_only                      (only show the saved results again)
Output:  stress_results/compare_sizes.csv, shape_plots/compare_sizes.png
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from classifiers import CLASSIFIERS, NO_TRAINING
from features import FEATURES, RadialPersistence
from helpers import Dataset, class_name, fit_predict, task_classes, task_labels, write_csv
from make_datasets import make_split
from persistence import COMPLEX_TYPES, DiagramCache

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "stress_results" / "compare_sizes.csv"
PICTURE = ROOT / "shape_plots" / "compare_sizes.png"

# name in the table -> (--method, --feat_args) of run_pipeline.py.  "+ ball" = with ball removal
METHODS = {
    "d2": ("d2", {}),
    "radial_hist": ("radial_hist", {}),
    "stats": ("stats", {}),
    "curves": ("curves", {}),
    "silh": ("silh", {}),
    "images": ("images", {}),
    "stats + ball": ("radial", {"inner": "stats"}),
    "curves + ball": ("radial", {"inner": "curves"}),
    "silh + ball": ("radial", {"inner": "silh"}),
    "images + ball": ("radial", {"inner": "images"}),
    "betti": ("betti", {}),
    "story": ("story", {}),
}
TRAINED = list(CLASSIFIERS)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 1000], help="Points per cloud.")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS, metavar="METHOD", help=", ".join(METHODS))
    parser.add_argument("--classifiers", nargs="*", default=TRAINED, choices=TRAINED)
    parser.add_argument("--train_size", type=int, default=50, help="Training clouds per shape.")
    parser.add_argument("--test_size", type=int, default=20, help="Test clouds per shape.")
    parser.add_argument("--max_noise", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--complex_type", default="alpha", choices=COMPLEX_TYPES)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--append", action="store_true", help="Keep the saved results of other sizes and methods.")
    parser.add_argument("--plot_only", action="store_true", help="Only show the saved results again.")
    return parser.parse_args()


def precompute(names, clouds, diagrams, pool):
    """Compute all diagrams that the chosen methods need, in parallel. Kept in memory until the next size."""
    methods = {METHODS[name][0] for name in names}
    needed = list(clouds) if methods - {"d2", "radial_hist", "story"} else []
    if "radial" in methods:
        radii = RadialPersistence(diagrams).radii
        rest = [RadialPersistence.remove_ball(x, r) for x in clouds for r in radii if r > 0]
        needed += [x for x in rest if len(x) >= 2]
    for start in range(0, len(needed), 1000):
        before = set(diagrams._memory)
        diagrams.precompute(needed[start : start + 1000], pool)
        for key in diagrams._memory.keys() - before:  # float32 needs half the memory
            small = [dg.astype(np.float32) for dg in diagrams._memory[key]]
            diagrams._memory[key] = [dg[dg[:, 1] > dg[:, 0]] for dg in small]  # bars that rounding made empty


def transform(name, extractor, clouds, pool):
    if METHODS[name][0] == "story":  # slow, needs no fitting: one cloud per process
        return np.array(list(pool.map(extractor.extract, clouds, chunksize=4)))
    return extractor.transform(clouds)


def seconds_per_cloud(extractor, diagrams, clouds):
    """Time for one new cloud on one processor core, diagrams included."""
    saved, diagrams._memory = diagrams._memory, {}
    start = time.perf_counter()
    extractor.transform(clouds)
    seconds = (time.perf_counter() - start) / len(clouds)
    diagrams._memory = saved
    return round(seconds, 3)


def compare(n_points, args, pool):
    """All chosen methods and classifiers for one number of points. Yields one table row at a time."""
    train, test = (Dataset(**{k: d[k] for k in Dataset._fields}) for d in (
        make_split(args.train_size, n_points, args.max_noise, args.seed + 1),
        make_split(args.test_size, n_points, args.max_noise, args.seed + 2),
    ))
    diagrams = DiagramCache(None, args.complex_type)
    precompute(args.methods, [*train.X, *test.X], diagrams, pool)

    for name in args.methods:
        method, feat_args = METHODS[name]
        # story is sent to other processes, so it gets an empty cache and not all saved diagrams
        cache = DiagramCache(None, args.complex_type) if method == "story" else diagrams
        extractor = FEATURES[method](cache, **feat_args).fit(train.X)
        feat_test = transform(name, extractor, test.X, pool)
        feat_train = transform(name, extractor, train.X, pool) if args.classifiers else None
        seconds = seconds_per_cloud(extractor, cache, test.X[:26])

        jobs = [(clf, task) for clf in args.classifiers for task in ("shape", "homology")]
        jobs += [(clf, task) for clf, (needs, task) in NO_TRAINING.items() if needs == method]
        for clf, task in jobs:
            untrained = clf in NO_TRAINING
            x, y = (feat_test[:0], np.array([])) if untrained else (feat_train, task_labels(train, task))
            truth, pred = task_labels(test, task), fit_predict(clf, x, y, feat_test, {})

            wrong = pred != truth
            classes = task_classes(test, task)
            pairs, count = np.unique([f"{classes[a]}->{class_name(classes, b)}" for a, b in zip(truth[wrong], pred[wrong])], return_counts=True)
            yield {
                "points": n_points,
                "task": task,
                "features": name,
                "classifier": clf,
                "right %": round(100 * (1 - wrong.mean()), 1),
                "wrong": wrong.sum(),
                "unknown": (pred < 0).sum(),
                "test clouds": len(truth),
                "training clouds": 0 if untrained else len(train.y),
                "seconds per cloud": seconds,
                "most common mistakes": ", ".join(f"{pairs[i]} {count[i]}" for i in np.argsort(-count)[:5]),
            }


def read_table():
    if not TABLE.exists():
        return []
    with open(TABLE, newline="") as f:
        return list(csv.DictReader(f))


def print_methods(rows, task, classifier):
    """Every method with the same classifier, one column per number of points. Rules without training below."""
    sizes = sorted({int(r["points"]) for r in rows})
    right = {(int(r["points"]), r["features"], r["classifier"]): r["right %"] for r in rows if r["task"] == task}
    print(f"\n{task.upper()}, right %, classifier {classifier}\n{'points per cloud':28s}" + "".join(f"{n:>9}" for n in sizes))
    lines = [(m, m, classifier) for m in METHODS]
    lines += [(f"{clf} (no training)", needs, clf) for clf, (needs, t) in NO_TRAINING.items() if t == task]
    for label, features, clf in lines:
        cells = [right.get((n, features, clf), "") for n in sizes]
        if any(cells):
            print(f"{label:28s}" + "".join(f"{c:>9}" for c in cells))


def print_classifiers(rows, task):
    """Every method with every classifier, for the largest clouds."""
    n = max(int(r["points"]) for r in rows)
    found = {(r["features"], r["classifier"]): r["right %"] for r in rows if int(r["points"]) == n and r["task"] == task}
    names = [c for c in TRAINED if any(clf == c for _, clf in found)]
    print(f"\n{task.upper()}, right %, {n} points\n{'classifier':28s}" + "".join(f"{c:>9}" for c in names))
    for m in METHODS:
        if any((m, c) in found for c in names):
            print(f"{m:28s}" + "".join(f"{found.get((m, c), ''):>9}" for c in names))


def plot(rows, classifier="rf"):
    """Shape recognition against the number of points: left without, right with ball removal."""
    colors = {"stats": "#257de0", "curves": "#f47230", "silh": "#1c9f77", "images": "#d5608f"}
    panels = [
        ("Full cloud", [("d2", "distance histogram (d2)", "#888888", "--")] + [(k, k, c, "-") for k, c in colors.items()]),
        ("With ball removal", [(f"{k} + ball", k, c, "-") for k, c in colors.items()] + [("story", "story", "#7a5cc9", "-")]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (title, lines) in zip(axes, panels):
        lines = [(f, classifier, label, c, s) for f, label, c, s in lines]
        if title != "Full cloud":
            lines.append(("story", "dictionary", "dictionary (no training)", "#222222", "--"))
        for features, clf, label, color, style in lines:
            line = sorted((int(r["points"]), float(r["right %"])) for r in rows
                          if (r["task"], r["features"], r["classifier"]) == ("shape", features, clf))
            if line:
                ax.plot(*zip(*line), style, color=color, marker="o", markersize=5, linewidth=2, label=label)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xscale("log")
        sizes = sorted({int(r["points"]) for r in rows})
        ax.set_xticks(sizes, sizes)
        ax.minorticks_off()
        ax.set_xlabel("points per cloud")
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    axes[0].set_ylabel(f"right shapes (%), {classifier}")
    fig.tight_layout()
    PICTURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PICTURE, dpi=130)
    print("\nsaved", PICTURE)


if __name__ == "__main__":
    args = parse_args()
    if not args.plot_only:
        rows = [r for r in read_table() if int(r["points"]) not in args.sizes or r["features"] not in args.methods] if args.append else []
        with ProcessPoolExecutor(max_workers=args.workers) as pool, threadpool_limits(1):
            for n_points in sorted(set(args.sizes)):
                for row in compare(n_points, args, pool):
                    rows.append(row)
                    write_csv(TABLE, rows)  # saved after every step, so nothing is lost if you stop it
                    print(f"{row['points']:6d} {row['task']:9s}{row['features']:15s}{row['classifier']:11s}"
                          f"{row['right %']:6.1f} %   {row['wrong']:4d} wrong   {row['seconds per cloud']:7.3f} s per cloud", flush=True)
    rows = read_table()
    main_classifier = next((c for c in TRAINED if any(r["classifier"] == c for r in rows)), "rf")
    for task in ("shape", "homology"):
        print_methods(rows, task, main_classifier)
        print_classifiers(rows, task)
    plot(rows, main_classifier)
