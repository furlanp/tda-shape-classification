"""report_experiments.py: all experiments of the report (Sections 3.3, 4 and 5).

Every method gets the same clouds: one training set, one validation set (only for choosing parameters)
and 10 independent test sets. Results are reported as mean +- standard deviation over the 10 test sets.

Run:     python src/report_experiments.py tune          parameters, chosen on the validation set
         python src/report_experiments.py cutoffs       the cutoffs K1, K2, chosen on the validation set
         python src/report_experiments.py main          Section 4.2, all sizes (slow, about 2 hours on 2 cores)
         python src/report_experiments.py rips          Section 4.1, Rips against alpha on equal clouds
         python src/report_experiments.py unseen        Section 4.4, leave one shape out
         python src/report_experiments.py classifiers   appendix: other classifiers
Output:  report_results/*.csv, *.json, *.npz
"""

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import ball_dictionary
import betti_alpha
from ball_dictionary import look_up, make_story
from classifiers import CLASSIFIERS, BettiRule
from features import FEATURES, BettiNumbers, FeatureExtractor, radial_distances
from helpers import write_csv
from make_datasets import CLASSES, HOMOLOGY_CLASSES, HOMOLOGY_LABELS, make_split
from persistence import DiagramCache, compute_diagrams

# only the 26 shapes of the dataset: the dictionary also has entries for a few other shapes
ball_dictionary.CONTAINS[:] = [(story, name) for story, name in ball_dictionary.CONTAINS if name in CLASSES]

OUT = Path(__file__).resolve().parent.parent / "report_results"
SIZES = (250, 500, 1000, 2000)
N_TRAIN, N_VAL, N_TEST, N_SETS = 50, 50, 20, 10  # clouds per shape, number of test sets
NOISE = 0.02
SEED_TRAIN, SEED_VAL, SEED_TEST = 1, 2, 11  # test sets use the seeds 11, 12, ..., 20
WORKERS = os.cpu_count()
INNER = ("stats", "curves", "silh", "images", "betti")


# ---------------------------------------------------------------- features that are not in features.py
class PointCounts(FeatureExtractor):
    """Fraction of points left after each ball removal: ball removal without homology."""

    def __init__(self, diagrams, n_radii=10):
        super().__init__(diagrams)
        self.radii = np.arange(n_radii) / n_radii

    def extract(self, points):
        distance = radial_distances(points)
        return np.array([(distance >= r).mean() for r in self.radii])


class SafeBetti(BettiNumbers):
    """Betti numbers, 0 0 0 if almost no points are left. Capped at 9, like the 10 longest bars of H0."""

    def extract(self, points):
        return np.zeros(3) if len(points) < 30 else np.minimum(super().extract(points), 9)


class Nearest(FeatureExtractor):
    """1% quantile of the distances from the centroid, relative to the largest one (needed by the dictionary)."""

    def extract(self, points):
        return np.array([np.quantile(radial_distances(points), 0.01)])


FEATURES.update({"counts": PointCounts, "betti": SafeBetti, "nearest": Nearest})


def ball(inner, params, n_radii):
    """--method radial with the removal radii 0, 1/R, ..., (R-1)/R."""
    return "radial", {"inner": inner, "n_radii": n_radii, "max_radius": 1 - 1 / n_radii, **params.get(inner, {})}


def methods(params):
    """name -> (key in FEATURES, arguments) for the main comparison."""
    n = params["n_radii"]
    table = {"d2": ("d2", params["d2"]), "counts": ("counts", {"n_radii": n}), "nearest": ("nearest", {})}
    table.update({m: (m, params.get(m, {})) for m in INNER})
    table.update({f"{m} + ball": ball(m, params, n) for m in INNER})
    return table


# ---------------------------------------------------------------- computing features in parallel

CACHE = DiagramCache(compact=True)  # diagrams of the current clouds, only in memory
EXTRACTORS, CLOUDS = {}, None  # read by the worker processes, which are copies of this process


def diagrams_after_removals(job):
    i, radii = job
    x, distance = CLOUDS[i], radial_distances(CLOUDS[i])
    rest = [x if r == 0 else x[distance >= r] for r in radii]
    return [(CACHE._key(p), CACHE.compute(p)) for p in rest if len(p) >= 2]


def features_of(i):
    row = [np.asarray(e.extract(CLOUDS[i]), dtype=np.float32) for e in EXTRACTORS.values()]
    if len(CACHE._memory) < 100:
        CACHE._memory.clear()  # test clouds: nothing is needed twice
    return row


def run(function, jobs, chunk=8):
    with get_context("fork").Pool(WORKERS) as pool:
        return pool.map(function, jobs, chunksize=chunk)


def fit(table, clouds, radii):
    """Compute the diagrams of the training clouds and fit every extractor on them."""
    global CLOUDS, EXTRACTORS
    CLOUDS, EXTRACTORS = clouds, {}
    CACHE._memory.clear()
    for found in run(diagrams_after_removals, [(i, radii) for i in range(len(clouds))]):
        CACHE._memory.update(found)
    EXTRACTORS = {name: FEATURES[key](CACHE, **args).fit(clouds) for name, (key, args) in table.items()}


def transform(clouds, keep_diagrams=False):
    global CLOUDS
    CLOUDS = clouds
    if not keep_diagrams:
        CACHE._memory.clear()
    rows = run(features_of, range(len(clouds)))
    return {name: np.array([r[k] for r in rows]) for k, name in enumerate(EXTRACTORS)}


def radii_for(*numbers):
    return sorted({k / n for n in numbers for k in range(n)})


def split(n_points, which, size=None):
    seed = {"train": SEED_TRAIN, "val": SEED_VAL}.get(which, None)
    seed = SEED_TEST + which if seed is None else seed
    size = size or {"train": N_TRAIN, "val": N_VAL}.get(which, N_TEST)
    data = make_split(size, n_points, NOISE, seed)
    return data["X"], data["y"]


def test_sets(n_points):
    sets = [split(n_points, k) for k in range(N_SETS)]
    return np.concatenate([x for x, _ in sets]), np.array([y for _, y in sets])


def predict(classifier, x_train, y_train, x_test):
    with threadpool_limits(WORKERS):
        return CLASSIFIERS[classifier]().fit(x_train, y_train).predict(x_test)


def dictionary(betti_ball, nearest):
    """Shape labels from the sequences of Betti numbers, -1 if no entry fits."""
    answers = []
    for row, near in zip(betti_ball, nearest[:, 0]):
        name = look_up(make_story([b for b in row.reshape(-1, 3) if b.any()]), near)
        answers.append(CLASSES.index(name) if name in CLASSES else -1)
    return np.array(answers)


def accuracy(pred, truth):
    """Mean and standard deviation (in %) over the test sets. pred, truth: (sets, clouds)."""
    values = 100 * (pred.reshape(truth.shape) == truth).mean(axis=1)
    return values.mean(), values.std(ddof=1)


def params_found():
    return json.loads((OUT / "params.json").read_text())


def load_cutoffs():
    path = OUT / "best_cutoffs.json"
    if not path.exists():
        raise FileNotFoundError("Betti thresholds have not been selected. Run the cutoffs experiment first.")

    betti_alpha.K1, betti_alpha.K2 = json.loads(path.read_text())


# ---------------------------------------------------------------- experiments
def tune(n_points=500):
    """Every feature extractor separately, with the same random forest, on the validation set."""
    grids = {
        "d2": [{"n_bins": b} for b in (32, 64, 128)],
        "curves": [{"n_times": t} for t in (32, 64, 128)],
        "silh": [{"p": p, "n_times": t} for t in (32, 64, 128) for p in (0, 0.5, 1, 2)],
        "images": [{"resolution": r, "sigma": s} for r in (10, 20) for s in (0.5, 1.0, 2.0)],
    }
    (x_train, y_train), (x_val, y_val) = split(n_points, "train"), split(n_points, "val")
    rows, params = [], {}

    def score(table, radii):
        fit(table, x_train, radii)
        a, b = transform(x_train, keep_diagrams=True), transform(x_val)
        scores = {}
        for name in table:
            scores[name] = 100 * (predict("rf", a[name], y_train, b[name]) == y_val).mean()
            rows.append({"features": name, "validation accuracy": round(scores[name], 2)})
            print(name, round(scores[name], 2), flush=True)
            write_csv(OUT / "tuning.csv", rows)
        return scores, b

    table = {f"{m} {json.dumps(g)}": (m, g) for m, grid in grids.items() for g in grid}
    scores, _ = score(table, [0])
    for m, grid in grids.items():
        params[m] = max(grid, key=lambda g: scores[f"{m} {json.dumps(g)}"])  # first one wins if equal

    totals = {}
    for n in (5, 10, 20):
        table = {f"{m} + ball, R={n}": ball(m, params, n) for m in INNER}
        table[f"counts, R={n}"] = ("counts", {"n_radii": n})
        table[f"nearest, R={n}"] = ("nearest", {})
        scores, b = score(table, radii_for(n))
        right = 100 * (dictionary(b[f"betti + ball, R={n}"], b[f"nearest, R={n}"]) == y_val).mean()
        rows.append({"features": f"dictionary, R={n}", "validation accuracy": round(right, 2)})
        print(f"dictionary, R={n}", round(right, 2), flush=True)
        totals[n] = np.mean([scores[f"{m} + ball, R={n}"] for m in INNER])
    params["n_radii"] = max(totals, key=totals.get)
    write_csv(OUT / "tuning.csv", rows)
    (OUT / "params.json").write_text(json.dumps(params, indent=1))
    print(totals, params)


def cutoffs():
    """Homology accuracy of the Betti estimate for a grid of K1 and K2, on the validation clouds of all sizes."""
    k1s, k2s = (2, 2.5, 2.75, 3, 3.25, 3.5, 4, 5, 6), (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2, 2.5, 3)
    global CLOUDS
    result = {}
    for n in SIZES:
        CLOUDS, y = split(n, "val")
        found = run(diagrams_after_removals, [(i, [0]) for i in range(len(CLOUDS))])
        betti = HOMOLOGY_CLASSES[HOMOLOGY_LABELS[y]]
        table = np.zeros((len(k1s), len(k2s)))
        for a, k1 in enumerate(k1s):
            for b, k2 in enumerate(k2s):
                betti_alpha.K1, betti_alpha.K2 = k1, k2
                guess = [betti_alpha.count_bars(f[0][1], x) for f, x in zip(found, CLOUDS)]
                table[a, b] = 100 * (np.array(guess) == betti).all(axis=1).mean()
        result[n] = table.round(2).tolist()
        print(n, "\n", table.round(1), flush=True)
    mean = np.mean(list(result.values()), axis=0)
    a, b = np.unravel_index(mean.argmax(), mean.shape)
    print("mean\n", mean.round(1), "best", k1s[a], k2s[b])
    (OUT / "best_cutoffs.json").write_text(json.dumps([k1s[a], k2s[b]]))
    (OUT / "cutoffs.json").write_text(json.dumps({"K1": k1s, "K2": k2s, "accuracy": result, "mean": mean.round(2).tolist()}))


def main_comparison(sizes=SIZES):
    params = params_found()
    table = methods(params)
    for n in sizes:
        start = time.time()
        x_train, y_train = split(n, "train")
        x_test, y_test = test_sets(n)
        fit(table, x_train, radii_for(params["n_radii"]))
        a, b = transform(x_train, keep_diagrams=True), transform(x_test)
        a["stats + counts"], b["stats + counts"] = (np.hstack([f["stats"], f["counts"]]) for f in (a, b))
        a["betti + ball + counts"], b["betti + ball + counts"] = (np.hstack([f["betti + ball"], f["counts"]]) for f in (a, b))
        np.savez_compressed(
            OUT / f"features_{n}.npz",
            y_train=y_train,
            y_test=y_test,
            **{f"train {k}": v for k, v in a.items()},
            **{f"test {k}": v for k, v in b.items()},
        )
        pred = {}
        for name in [m for m in a if m != "nearest"]:
            for task, labels in (("shape", y_train), ("homology", HOMOLOGY_LABELS[y_train])):
                pred[f"{task} {name}"] = predict("rf", a[name], labels, b[name])
        pred["shape dictionary"] = dictionary(b["betti + ball"], b["nearest"])
        pred["homology estimate"] = BettiRule().fit(None, None).predict(b["betti"])
        np.savez_compressed(OUT / f"predictions_{n}.npz", y_test=y_test, **pred)
        for name, p in pred.items():
            truth = y_test if name.startswith("shape") else HOMOLOGY_LABELS[y_test]
            print(n, f"{name:28s} %.2f +- %.2f" % accuracy(p, truth), flush=True)
        print(n, "done in", round((time.time() - start) / 60, 1), "min", flush=True)


def unseen(n=500):
    """Leave one shape out: train on 25 shapes, predict the homology class of the 26th."""
    d = np.load(OUT / f"features_{n}.npz")
    y_train, y_test = d["y_train"], d["y_test"]
    names = [k[6:] for k in d.files if k.startswith("train ") and k != "train nearest"]
    pred = {}
    for name in names:
        a, b, answer = d[f"train {name}"], d[f"test {name}"], np.zeros(y_test.size, int)
        for shape in range(len(CLASSES)):
            keep, ask = y_train != shape, y_test.ravel() == shape
            answer[ask] = predict("rf", a[keep], HOMOLOGY_LABELS[y_train[keep]], b[ask])
        pred[name] = answer
        print(f"{name:20s} %.2f +- %.2f" % accuracy(answer, HOMOLOGY_LABELS[y_test]), flush=True)
        np.savez_compressed(OUT / f"unseen_{n}.npz", y_test=y_test, **pred)


def classifiers(n=500):
    d = np.load(OUT / f"features_{n}.npz")
    rows = []
    for name in ["d2", "counts"] + list(INNER) + [f"{m} + ball" for m in INNER]:
        for clf in CLASSIFIERS:
            m, s = accuracy(predict(clf, d[f"train {name}"], d["y_train"], d[f"test {name}"]), d["y_test"])
            rows.append({"features": name, "classifier": clf, "mean": round(m, 2), "std": round(s, 2)})
            print(*rows[-1].values(), flush=True)
        write_csv(OUT / "classifiers.csv", rows)


def one_time(job):
    points, kind = job
    with threadpool_limits(1):
        start = time.perf_counter()
        compute_diagrams(points, kind)
        return time.perf_counter() - start


def rips(sizes=(100, 200, 300), time_only=(500,)):
    """Alpha and Rips on exactly the same clouds: accuracy without ball removal, and time per cloud."""
    params = params_found()
    table = {m: (m, params.get(m, {})) for m in INNER}
    rows = []
    for n in (*sizes, *time_only):
        x, _ = split(n, 0, size=N_TEST if n < 400 else 5)
        for kind in ("alpha", "rips"):
            t = np.array([one_time((c, kind)) for c in x])  # one cloud at a time, one core
            rows.append(
                {
                    "points": n,
                    "complex": kind,
                    "what": "seconds",
                    "mean": t.mean(),
                    "std": t.std(ddof=1),
                    "median": np.median(t),
                    "max": t.max(),
                    "clouds": len(t),
                }
            )
            print(*rows[-1].values(), flush=True)
        write_csv(OUT / "rips_time.csv", rows)
    rows = []
    for n in sizes:
        (x_train, y_train), (x_test, y_test) = split(n, "train"), test_sets(n)
        for kind in ("alpha", "rips"):
            CACHE.complex_type = kind
            fit(table, x_train, [0])
            a, b = transform(x_train, keep_diagrams=True), transform(x_test)
            for name in table:
                m, s = accuracy(predict("rf", a[name], y_train, b[name]), y_test)
                rows.append({"points": n, "complex": kind, "features": name, "mean": round(m, 2), "std": round(s, 2)})
                print(*rows[-1].values(), flush=True)
            write_csv(OUT / "rips_accuracy.csv", rows)
    CACHE.complex_type = "alpha"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = {"cutoffs": cutoffs, "tune": tune, "main": main_comparison, "rips": rips, "unseen": unseen, "classifiers": classifiers}
    for name in sys.argv[1:]:
        print("==", name, flush=True)

        if name in ("tune", "main", "rips"):
            load_cutoffs()

        jobs[name]()
