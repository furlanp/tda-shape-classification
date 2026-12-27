"""Compare (feature extractor, classifier) combinations on the shape classification task."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from classifiers import CLASSIFIERS
from helpers import extract_features, fit_predict, load_dataset, write_csv
from persistence import DiagramCache

UNCUT = ("stats", "curves", "images", "silh")
EXTRACTORS = ("d2", *UNCUT, *("radial_" + m for m in UNCUT))


def resolve(name):
    """Feature extractor -> (key in FEATURES, fixed feature arguments)."""
    if name.startswith("radial_") and name.removeprefix("radial_") in UNCUT:
        return "radial", {"inner": name.removeprefix("radial_")}
    return name, {}


def compare(train, test, diagrams, params):
    y_train, y_test = train.y, test.y
    results = []

    for name in EXTRACTORS:
        key, fixed = resolve(name)
        features = {}  # reused when classifiers share feature arguments

        for clf in CLASSIFIERS:
            print(name, clf)

            comb_params = params.get(name, {}).get(clf, {})
            feat_args = {**comb_params.get("feat", {}), **fixed}
            clf_args = comb_params.get("clf", {})

            cache_key = json.dumps(feat_args, sort_keys=True)
            if cache_key not in features:
                features[cache_key] = extract_features(key, train.X, test.X, diagrams, feat_args)
            feat_train, feat_test = features[cache_key]

            pred = fit_predict(clf, feat_train, y_train, feat_test, clf_args)
            results.append(
                {
                    "extractor": name,
                    "classifier": clf,
                    "n_test": len(y_test),
                    "n_correct": int((pred == y_test).sum()),
                    "feat_args": cache_key,
                    "clf_args": json.dumps(clf_args),
                }
            )

    return results


def plot_heatmap(results, path):
    extractors = list(dict.fromkeys(r["extractor"] for r in results))
    classifiers = list(dict.fromkeys(r["classifier"] for r in results))

    acc = np.zeros((len(extractors), len(classifiers)))
    for r in results:
        acc[extractors.index(r["extractor"]), classifiers.index(r["classifier"])] = r["n_correct"] / r["n_test"]

    fig, ax = plt.subplots(figsize=(6, 0.5 * len(extractors) + 1.5), layout="constrained")
    im = ax.imshow(acc, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(classifiers)), classifiers)
    ax.set_yticks(range(len(extractors)), extractors)

    middle = (acc.min() + acc.max()) / 2
    for (i, j), value in np.ndenumerate(acc):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="black" if value > middle else "white")

    fig.colorbar(im, ax=ax, label="test accuracy")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("datasets"))
    parser.add_argument("--cache_dir", type=Path, default=Path("cache/diagrams"))
    parser.add_argument("--exp_dir", type=Path, default=Path("comparison/methods"))
    parser.add_argument("--params", type=Path, help="Path to a .json with params")
    args = parser.parse_args()

    params = json.loads(args.params.read_text()) if args.params else {}

    train, test = [load_dataset(args.data_dir / f"{s}.npz") for s in ("train", "test")]

    diagrams = DiagramCache(args.cache_dir, "alpha")

    results = compare(train, test, diagrams, params)

    out_dir = args.exp_dir / datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "all_results.csv", results)
    plot_heatmap(results, out_dir / "accuracy_heatmap.png")


if __name__ == "__main__":
    main()
