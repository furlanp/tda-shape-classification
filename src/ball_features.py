
import csv
from multiprocessing import Pool
from pathlib import Path

import gudhi
import numpy as np
from gudhi.representations import BettiCurve
from sklearn.ensemble import RandomForestClassifier

from ball_dictionary import remove_ball
from baseline_d2 import d2_histogram, estimate_max_dist

SIZES = [0, .2, .4, .5, .6, .7, .8, .9]          # 0 = full cloud
GRID = np.linspace(0, 1.5, 30)
OUT = Path(__file__).resolve().parent.parent / "data" / "stress_results"


def diagrams(points):
    """H0, H1, H2 of the alpha complex, without the infinite bar."""
    tree = gudhi.AlphaComplex(points=points).create_simplex_tree(output_squared_values=False)
    tree.compute_persistence(homology_coeff_field=2)
    bars = [tree.persistence_intervals_in_dimension(k).reshape(-1, 2) for k in range(3)]
    return [b[np.isfinite(b[:, 1])] for b in bars]


def statistics(bars):
    """10 numbers per diagram: how many bars, mean / spread / sum of the lengths, 3 longest, mean birth / death, max death."""
    result = []
    for b in bars:
        length = np.sort(b[:, 1] - b[:, 0])[::-1] if len(b) else np.zeros(1)
        top = np.append(length, np.zeros(3))[:3]
        birth, death = (b[:, 0], b[:, 1]) if len(b) else (np.zeros(1), np.zeros(1))
        result += [len(b), length.mean(), length.std(), length.sum(), *top, birth.mean(), death.mean(), death.max()]
    return result


def curves(bars):
    curve = BettiCurve(predefined_grid=GRID)
    return np.concatenate([curve(b) if len(b) else np.zeros(len(GRID)) for b in bars])


def features(points):
    """One row of statistics and one row of curves for every ball size."""
    rows = []
    for size in SIZES:
        rest = remove_ball(points.astype(float), size)
        bars = diagrams(rest) if len(rest) >= 5 else [np.zeros((0, 2))] * 3
        rows.append((statistics(bars), curves(bars)))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    max_dist = estimate_max_dist("datasets/train.npz")
    X, y = {}, {}
    for split in ("train", "val", "test"):
        data = np.load(f"datasets/{split}.npz", allow_pickle=True)
        y[split], classes = data["y"], data["classes"]
        with Pool() as pool:
            rows = pool.map(features, data["X"], chunksize=20)
        stats, curve = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        n = len(stats)
        X[split] = {
            "statistics, full cloud": stats[:, 0],
            "statistics, with ball removal": stats.reshape(n, -1),
            "Betti curves, full cloud": curve[:, 0],
            "Betti curves, with ball removal": curve.reshape(n, -1),
            "distance histogram (not topology)": np.array([d2_histogram(p, max_dist) for p in data["X"]]),
        }
        X[split]["statistics with ball removal + distance histogram"] = np.hstack(
            [X[split]["statistics, with ball removal"], X[split]["distance histogram (not topology)"]])

    with open(OUT / "ball_features.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["features", "validation right %", "test right %", "test wrong", "test clouds", "most common mistakes (test)"])
        for name in X["train"]:
            model = RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1).fit(X["train"][name], y["train"])
            val, pred = model.score(X["val"][name], y["val"]), model.predict(X["test"][name])
            wrong = pred != y["test"]
            pairs, count = np.unique([f"{classes[a]}->{classes[b]}" for a, b in zip(y["test"][wrong], pred[wrong])], return_counts=True)
            top = ", ".join(f"{pairs[i]} {count[i]}" for i in np.argsort(-count)[:6])
            w.writerow([name, round(100 * val, 1), round(100 * (1 - wrong.mean()), 1), wrong.sum(), len(wrong), top])
            print(f"{name:52s} val {100 * val:5.1f}%   test {100 * (1 - wrong.mean()):5.1f}%   wrong {wrong.sum():3d}   {top}", flush=True)
