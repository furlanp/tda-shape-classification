from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

N_BINS = 64
OUT = Path("missclassified")
OUT.mkdir(exist_ok=True)


def estimate_max_dist(train_path="datasets/train.npz", q=0.999):
    """Estimate the range of the pairwise distances from the training set."""
    X = np.load(train_path, allow_pickle=True)["X"]
    return max(np.quantile(pdist(x), q) for x in X)


def d2_histogram(points, max_dist):
    """Fraction of point pairs falling in each distance bin."""
    d = np.minimum(pdist(points), max_dist)  # large distances go in the last bin
    counts, _ = np.histogram(d, bins=N_BINS, range=(0, max_dist))
    return counts / counts.sum()


def load(path, max_dist):
    data = np.load(path, allow_pickle=True)  # allow_pickle only for params
    features = np.array([d2_histogram(x, max_dist) for x in data["X"]])
    return features, data["y"], data["classes"]


def plot_misclassified(path, pred, rows=3, cols=3):
    """Plot every misclassified cloud, save as PNG."""
    data = np.load(path, allow_pickle=True)
    X, y, noise, classes = data["X"], data["y"], data["noise"], data["classes"]

    wrong = np.flatnonzero(pred != y)
    wrong = wrong[np.lexsort((pred[wrong], y[wrong]))]  # group similar mistakes
    print(f"\n{len(wrong)} of {len(y)} examples misclassified")

    for i in wrong:
        print(i, classes[y[i]], "->", classes[pred[i]], data["params"][i])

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
        fig.savefig(OUT / f"page_{page:02d}.png", dpi=150)

    plt.show()


if __name__ == "__main__":
    max_dist = estimate_max_dist("datasets/train.npz")

    X_train, y_train, classes = load("datasets/train.npz", max_dist)
    X_val, y_val, _ = load("datasets/val.npz", max_dist)
    X_test, y_test, _ = load("datasets/test.npz", max_dist)

    model = RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1)
    model.fit(X_train, y_train)

    print(f"Validation accuracy: {model.score(X_val, y_val):.3f}")
    print(f"Test accuracy:       {model.score(X_test, y_test):.3f}\n")

    pred = model.predict(X_test)
    print(classification_report(y_test, pred, target_names=classes, digits=3))

    print("Confusion matrix (rows = true, columns = predicted):")
    for name, row in zip(classes, confusion_matrix(y_test, pred)):
        print(f"{name:>14} " + " ".join(f"{v:3d}" for v in row))

    plot_misclassified("datasets/test.npz", pred)
