"""Tune a feature extractor and classifier on val.npz. Same CLI as run_pipeline.py."""

from sklearn.metrics import accuracy_score
from sklearn.model_selection import ParameterGrid

from helpers import extract_features, fit_predict, load_dataset, task_labels
from persistence import DiagramCache
from run_pipeline import parse_args

# Keys must match --method names; parameters must match argument names in run_pipeline.py
FEATURE_GRIDS = {
    "d2": {"n_bins": [32, 64, 128]},
    "radial_hist": {"n_bins": [32, 64, 128]},
    "curves": {"n_times": [32, 64, 128]},
    "images": {"resolution": [10, 20], "sigma": [0.5, 1.0, 2.0]},
    "silh": {"p": [0, 0.5, 1, 2], "n_times": [32, 64, 128]},
    "radial": {"inner": ["stats", "curves", "silh"], "n_radii": [5, 10]},
    "stats_counts": {"n_radii": [5, 10]},
}

# Passed to model.set_params
CLASSIFIER_GRIDS = {
    "rf": {"n_estimators": [300, 500], "max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 3]},
    "extra": {"n_estimators": [300, 500], "max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 3]},
    "svm": {"svc__C": [1.0, 10.0, 100.0]},
    "knn": {"kneighborsclassifier__n_neighbors": [5, 10, 25, 50, 100], "kneighborsclassifier__weights": ["uniform", "distance"]},
}


def as_cli(params):
    return " ".join(f"{k}={v}" for k, v in params.items())


def make_grid(grid, fixed):
    """Values given on the command line replace the grid's values."""
    return ParameterGrid({**grid, **{k: [v] for k, v in fixed.items()}})


def main():
    args = parse_args()

    train, val = [load_dataset(args.data_dir / f"{s}.npz") for s in ("train", "val")]
    diagrams = DiagramCache(None if args.no_cache else args.cache_dir, args.complex_type, args.max_edge_length)

    feat_grid = make_grid(FEATURE_GRIDS.get(args.method, {}), args.feat_args)
    clf_grid = make_grid(CLASSIFIER_GRIDS.get(args.classifier, {}), args.clf_args)

    best_score, best = -1.0, None

    for feat_params in feat_grid:
        feat_train, feat_val = extract_features(args.method, train.X, val.X, diagrams, feat_params)

        # Features are reused for every classifier setting
        for clf_params in clf_grid:
            pred = fit_predict(args.classifier, feat_train, task_labels(train, args.task), feat_val, clf_params)
            score = accuracy_score(task_labels(val, args.task), pred)
            print(f"{feat_params} {clf_params} val={score:.4f}")

            if score > best_score:
                best_score = score
                best = (feat_params, clf_params)

    feat_params, clf_params = best
    print(f"\nBest: {feat_params} {clf_params} val={best_score:.4f}")
    print(f"--method {args.method} --feat_args {as_cli(feat_params)} --classifier {args.classifier} --clf_args {as_cli(clf_params)}")


if __name__ == "__main__":
    main()
