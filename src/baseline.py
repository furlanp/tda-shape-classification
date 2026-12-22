from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from gudhi import AlphaComplex
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

OUT = Path("missclassified")
OUT.mkdir(exist_ok=True, parents=True)


def load_dataset(path):
    data = np.load(path, allow_pickle=True)  # allow_pickle only for params
    return data["X"], data["y"], data["classes"], data["noise"], data["params"]


def estimate_max_dist(X, q=0.999):
    """Estimate the range of the pairwise distances from the given point cloud."""
    return max(np.quantile(pdist(x), q) for x in X)


def d2_histogram(points, max_dist, n_bins):
    """Fraction of point pairs falling in each distance bin."""
    d = np.minimum(pdist(points), max_dist)  # large distances go in the last bin
    counts, _ = np.histogram(d, bins=n_bins, range=(0, max_dist))
    return counts / counts.sum()


def persistence_diagrams(points):
    """Compute persistent statistics from a 3D point cloud."""
    st = AlphaComplex(points=points).create_simplex_tree()
    st.compute_persistence()
    return [np.sqrt(np.maximum(st.persistence_intervals_in_dimension(d), 0)) for d in range(3)]


def persistent_statistics(dgms):
    """Returns 8 statistics for each homology dimension H0, H1, H2."""
    features = []

    for dg in dgms:
        n_infinite = np.isinf(dg[:, 1]).sum()

        finite = dg[np.isfinite(dg[:, 1])]
        lifetimes = finite[:, 1] - finite[:, 0]

        if len(lifetimes) == 0:
            features.extend([0.0, n_infinite] + [0.0] * 6)
            continue

        total = lifetimes.sum()

        if total > 0:
            probabilities = lifetimes / total
            ent = -np.sum(probabilities * np.log(probabilities))
        else:
            ent = 0.0

        features.extend(
            [
                len(lifetimes),
                n_infinite,
                lifetimes.mean(),
                lifetimes.std(),
                lifetimes.max(),
                np.median(lifetimes),
                total,
                ent,
            ]
        )

    return np.array(features)


def estimate_betti_range(D):
    # D contains persistence diagrams for train instances
    return max((dg[np.isfinite(dg[:, 1]), 1].max() for dgms in D for dg in dgms if np.any(np.isfinite(dg[:, 1]))), default=1.0)


def betti_curves(dgms, times):
    curves = []

    for dg in dgms:
        if len(dg) == 0:
            curves.extend(np.zeros(len(times)))
            continue

        alive = (dg[:, 0, None] <= times) & (times < dg[:, 1, None])  # broadcasting allows fast comparison
        curves.extend(alive.sum(axis=0))

    return np.asarray(curves)


def plot_misclassified(out_dir, test_dataset, pred, rows=3, cols=3):
    """Plot every misclassified cloud, save as PNG."""
    X, y, classes, noise, params = test_dataset
    out_dir.mkdir(exist_ok=True, parents=True)

    wrong = np.flatnonzero(pred != y)
    wrong = wrong[np.lexsort((pred[wrong], y[wrong]))]  # group similar mistakes
    print(f"\n{len(wrong)} of {len(y)} examples misclassified")

    for i in wrong:
        print(i, classes[y[i]], "->", classes[pred[i]], params[i])

    per_page = rows * cols

    for page, start in enumerate(range(0, len(wrong), per_page), 1):
        fig = plt.figure(figsize=(3.2 * cols, 3.4 * rows))

        for k, i in enumerate(wrong[start : start + per_page], 1):
            ax = fig.add_subplot(rows, cols, k, projection="3d")
            ax.scatter(*X[i].T, s=2)

            # Same scale on all axes, so shapes are not distorted
            lim = np.abs(X[i]).max()
            ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim))
            ax.set_box_aspect((1, 1, 1))
            ax.tick_params(labelsize=6)
            ax.set_title(
                f"#{i}  true: {classes[y[i]]}\npred: {classes[pred[i]]}  (noise {noise[i]:.3f})",
                fontsize=9,
            )

        fig.tight_layout()
        fig.savefig(out_dir / f"page_{page:02d}.png", dpi=150)

        plt.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--method", type=str, default="d2", choices=["d2", "stats", "curves"])
    parser.add_argument("--n_bins", type=int, default=64, help="Number of histogram bins for d2.")
    parser.add_argument("--n_times", type=int, default=64, help="Number of times for Betti curves.")
    args = parser.parse_args()

    # Ignore val dataset for now
    X_train, y_train, classes, _, _ = load_dataset("datasets/train.npz")
    test_dataset = load_dataset("datasets/test.npz")
    X_test, y_test, _, noise_test, _ = test_dataset

    D_train, D_test = None, None
    if args.method in ["stats", "curves"]:
        D_train = [persistence_diagrams(x) for x in X_train]
        D_test = [persistence_diagrams(x) for x in X_test]

    if args.method == "d2":
        max_dist = estimate_max_dist(X_train)
        feat_train = np.array([d2_histogram(x, max_dist, args.n_bins) for x in X_train])
        feat_test = np.array([d2_histogram(x, max_dist, args.n_bins) for x in X_test])
    elif args.method == "stats":
        feat_train = np.array([persistent_statistics(dgms) for dgms in D_train])
        feat_test = np.array([persistent_statistics(dgms) for dgms in D_test])
    else:  # curves
        max_death = estimate_betti_range(D_train)
        times = np.linspace(0, max_death, args.n_times)
        feat_train = np.array([betti_curves(dgms, times) for dgms in D_train])
        feat_test = np.array([betti_curves(dgms, times) for dgms in D_test])

    model = RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1)
    model.fit(feat_train, y_train)

    # print(f"Validation accuracy: {model.score(feat_val, y_val):.3f}")
    print(f"Test accuracy:       {model.score(feat_test, y_test):.3f}\n")

    pred = model.predict(feat_test)
    print(classification_report(y_test, pred, target_names=classes, digits=3))

    print("Confusion matrix (rows = true, columns = predicted):")
    for name, row in zip(classes, confusion_matrix(y_test, pred)):
        print(f"{name:>14} " + " ".join(f"{v:3d}" for v in row))

    plot_misclassified(OUT / args.method, test_dataset, pred)
