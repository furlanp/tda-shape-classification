import csv
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from classifiers import CLASSIFIERS, RULES
from features import FEATURES


class Dataset(NamedTuple):
    X: np.ndarray
    y: np.ndarray
    y_homology: np.ndarray
    betti: np.ndarray
    classes: np.ndarray
    noise: np.ndarray
    params: np.ndarray
    homology_classes: np.ndarray


def load_dataset(path: Path) -> Dataset:
    data = np.load(path, allow_pickle=True)  # allow_pickle only for params
    return Dataset(*(data[name] for name in Dataset._fields))


def task_labels(data, task):
    return data.y if task == "shape" else data.y_homology


def task_classes(data, task):
    return data.classes if task == "shape" else data.homology_classes


def class_name(classes, label):
    return "unknown" if label < 0 else classes[label]


def extract_features(method, train_X, other_X, diagrams, feat_args):
    extractor = FEATURES[method](diagrams, **feat_args).fit(train_X)
    return extractor.transform(train_X), extractor.transform(other_X)


def fit_predict(clf, train_X, train_y, other_X, clf_args):
    model = {**CLASSIFIERS, **RULES}[clf]().set_params(**clf_args)
    model.fit(train_X, train_y)
    return model.predict(other_X)


def print_report(out_file, y, pred, classes, split):
    labels = np.arange(len(classes))  # keeps names aligned even if a class is absent
    target_names = [str(c) for c in classes]

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with out_file.open("w", encoding="utf-8") as f:
        print(f"{split.capitalize()} accuracy: {accuracy_score(y, pred):.3f}\n", file=f)
        print(classification_report(y, pred, labels=labels, target_names=target_names, digits=3, zero_division=0), file=f)
        print("Confusion matrix (rows = true, columns = predicted):", file=f)
        for name, row in zip(target_names, confusion_matrix(y, pred, labels=labels)):
            print(f"{name:>16} " + " ".join(f"{v:3d}" for v in row), file=f)


def plot_misclassified(out_dir, out_file, dataset, pred, task, rows=3, cols=3):
    """Plot every misclassified cloud, save as PNG."""
    X, noise, params = dataset.X, dataset.noise, dataset.params
    y = task_labels(dataset, task)
    classes = task_classes(dataset, task)

    out_dir.mkdir(exist_ok=True, parents=True)
    for old_page in out_dir.glob("page_*.png"):  # drop pages from earlier runs
        old_page.unlink()

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    wrong = np.flatnonzero(pred != y)
    wrong = wrong[np.lexsort((pred[wrong], y[wrong]))]  # group similar mistakes

    with out_file.open("a", encoding="utf-8") as f:
        print(f"\n{len(wrong)} of {len(y)} examples misclassified", file=f)
        for i in wrong:
            print(i, classes[y[i]], "->", class_name(classes, pred[i]), "   params: ", params[i], file=f)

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
            ax.set_title(f"#{i}  true: {classes[y[i]]}\npred: {class_name(classes, pred[i])}  (noise {noise[i]:.3f})", fontsize=9)

        fig.tight_layout()
        fig.savefig(out_dir / f"page_{page:02d}.png", dpi=150)
        plt.close(fig)


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
