from argparse import ArgumentParser
from pathlib import Path

from classifiers import CLASSIFIERS
from features import FEATURES
from helpers import load_dataset, plot_misclassified, print_report
from persistence import COMPLEX_TYPES, DiagramCache


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--method", default="d2", choices=FEATURES)
    parser.add_argument("--task", default="shape", choices=["shape", "homology"], help="Classification task.")
    parser.add_argument("--complex_type", default="alpha", choices=COMPLEX_TYPES)  # Rips is too slow for now ...
    parser.add_argument("--max_edge_length", default=None, type=float, help="RipsComplex param.")
    parser.add_argument("--classifier", default="rf", choices=CLASSIFIERS)
    parser.add_argument("--n_bins", type=int, default=64, help="Number of histogram bins for d2.")
    parser.add_argument("--n_times", type=int, default=64, help="Number of times for Betti curves / silhouettes.")
    parser.add_argument("--data_dir", type=Path, default=Path("datasets"))
    parser.add_argument("--out_dir", type=Path, default=Path("missclassified"))
    parser.add_argument("--cache_dir", type=Path, default=Path("cache/diagrams"))
    parser.add_argument("--no_cache", action="store_true", help="Recompute all diagrams.")
    parser.add_argument("--resolution", type=int, default=20, help="Resolution of pesistence images.")
    parser.add_argument("--sigma", type=float, default=1.0, help="Blur width in persistence pixels.")
    parser.add_argument("--silh_p", type=float, default=2.0, help="Silhouette weight exponent.")
    parser.add_argument("--inner", default="stats", choices=["stats", "curves", "images", "silh"])
    parser.add_argument("--n_radii", type=int, default=10, dest="How many balls to remove in Radial persistence.")
    return parser.parse_args()


def main():
    args = parse_args()

    train = load_dataset(args.data_dir / "train.npz")
    test = load_dataset(args.data_dir / "test.npz")
    y_train = train.y if args.task == "shape" else train.y_homology
    y_test = test.y if args.task == "shape" else test.y_homology
    classes = test.classes if args.task == "shape" else test.homology_classes

    diagrams = DiagramCache(None if args.no_cache else args.cache_dir, args.complex_type, args.max_edge_length)
    extractor = FEATURES[args.method](args, diagrams).fit(train.X)  # train only
    feat_train = extractor.transform(train.X)
    feat_test = extractor.transform(test.X)

    if diagrams.hits or diagrams.misses:
        print(f"Diagrams: {diagrams.hits} loaded from cache, {diagrams.misses} computed")

    model = CLASSIFIERS[args.classifier]()
    model.fit(feat_train, y_train)
    pred = model.predict(feat_test)

    out_dir = args.out_dir / f"{args.method}_{args.classifier}_{args.task}"
    out_file = out_dir / "res.txt"

    print_report(out_file, y_test, pred, classes, "test")
    plot_misclassified(out_dir, out_file, test, pred, args.task)


if __name__ == "__main__":
    main()
