"""Tune a feature extractor and classifier on val.npz. Same CLI as run_pipeline.py."""

from argparse import Namespace

from sklearn.metrics import accuracy_score
from sklearn.model_selection import ParameterGrid

from classifiers import CLASSIFIERS
from features import FEATURES
from helpers import load_dataset, plot_misclassified, print_report
from persistence import DiagramCache
from run_pipeline import parse_args

# Keys must match --method names; parameters must match argument names in run_pipeline.py
FEATURE_GRIDS = {
    "d2": {"n_bins": [32, 64, 128]},
    "radial_hist": {"n_bins": [32, 64, 128]},
    "curves": {"n_times": [32, 64, 128]},
    "images": {"resolution": [10, 20], "sigma": [0.5, 1.0, 2.0]},
    "silh": {"silh_p": [0, 0.5, 1, 2], "n_times": [32, 64, 128]},
    "radial": {"inner": ["stats", "curves", "silh"], "n_radii": [5, 10]},
    "stats_counts": {"n_radii": [5, 10]},
}

# Passed to model.set_params
CLASSIFIER_GRIDS = {
    "rf": {"n_estimators": [300], "max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 3]},
    "extra": {"n_estimators": [300], "max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 3]},
    "svm": {"svc__C": [1.0, 10.0, 100.0]},
    "knn": {"kneighborsclassifier__n_neighbors": [5, 10, 25, 50, 100], "kneighborsclassifier__weights": ["uniform", "distance"]},
}


def main():
    args = parse_args()

    train = load_dataset(args.data_dir / "train.npz")
    val = load_dataset(args.data_dir / "val.npz")
    diagrams = DiagramCache(None if args.no_cache else args.cache_dir, args.complex_type, args.max_edge_length)

    y_train = train.y if args.task == "shape" else train.y_homology
    y_val = val.y if args.task == "shape" else val.y_homology

    best_score = -1.0
    best = None

    for feat_params in ParameterGrid(FEATURE_GRIDS.get(args.method, {})):
        run_args = Namespace(**{**vars(args), **feat_params})
        extractor = FEATURES[args.method](run_args, diagrams).fit(train.X)
        feat_train = extractor.transform(train.X)
        feat_val = extractor.transform(val.X)

        # Features are reused for every classifier setting
        for clf_params in ParameterGrid(CLASSIFIER_GRIDS.get(args.classifier, {})):
            model = CLASSIFIERS[args.classifier]().set_params(**clf_params)
            model.fit(feat_train, y_train)
            score = accuracy_score(y_val, model.predict(feat_val))
            print(f"{feat_params} {clf_params} val={score:.4f}")

            if score > best_score:
                best_score = score
                best = (feat_params, clf_params, extractor, model)

    feat_params, clf_params, extractor, model = best
    print(f"\nBest: {feat_params} {clf_params} val={best_score:.4f}")

    # Test set is used only once, after selection
    test = load_dataset(args.data_dir / "test.npz")
    y_test = test.y if args.task == "shape" else test.y_homology
    classes = test.classes if args.task == "shape" else test.homology_classes
    pred = model.predict(extractor.transform(test.X))

    out_dir = args.out_dir / f"{args.method}_{args.classifier}_{args.task}_tuned"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "res.txt"
    print_report(out_file, y_test, pred, classes, "test")
    plot_misclassified(out_dir, out_file, test, pred, args.task)


if __name__ == "__main__":
    main()
