import ast
from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path

from classifiers import CLASSIFIERS, NO_TRAINING, RULES
from features import FEATURES
from helpers import extract_features, fit_predict, load_dataset, plot_misclassified, print_report, task_classes, task_labels
from persistence import COMPLEX_TYPES, DiagramCache


def key_value(text):
    key, sep, value = text.partition("=")
    if not sep:
        raise ArgumentTypeError(f"expected key=value, got {text!r}")
    try:
        value = ast.literal_eval(value)  # numbers, None, True, tuples, ...
    except (ValueError, SyntaxError):
        pass  # keep as string
    return key, value


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--task", default="shape", choices=["shape", "homology"], help="Classification task.")
    parser.add_argument("--data_dir", type=str, default="datasets")
    parser.add_argument("--out_dir", type=str, default="missclassified")

    feat = parser.add_argument_group("features")
    feat.add_argument("--method", default="d2", choices=FEATURES)
    feat.add_argument("--feat_args", nargs="*", type=key_value, default=[], metavar="KEY=VALUE")

    clf = parser.add_argument_group("classifier")
    clf.add_argument("--classifier", default="rf", choices=[*CLASSIFIERS, *RULES])
    clf.add_argument("--clf_args", nargs="*", type=key_value, default=[], metavar="KEY=VALUE")

    ph = parser.add_argument_group("persistence")
    ph.add_argument("--complex_type", default="alpha", choices=COMPLEX_TYPES)  # careful: Rips can be quite slow
    ph.add_argument("--max_edge_length", default=None, type=float, help="RipsComplex param.")
    ph.add_argument("--cache_dir", type=str, default="cache/diagrams")
    ph.add_argument("--no_cache", action="store_true", help="Recompute all diagrams.")

    args = parser.parse_args()

    if args.classifier in NO_TRAINING and (args.method, args.task) != NO_TRAINING[args.classifier]:
        method, task = NO_TRAINING[args.classifier]
        parser.error(f"--classifier {args.classifier} works only with --method {method} --task {task}")

    args.feat_args = dict(args.feat_args)
    args.clf_args = dict(args.clf_args)

    args.data_dir = Path(args.data_dir)
    args.out_dir = Path(args.out_dir)
    args.cache_dir = Path(args.cache_dir)

    return args


def main():
    args = parse_args()

    train, test = [load_dataset(args.data_dir / f"{s}.npz") for s in ("train", "test")]
    if args.classifier in NO_TRAINING:
        train = train._replace(X=train.X[:0], y=train.y[:0], y_homology=train.y_homology[:0])

    diagrams = DiagramCache(None if args.no_cache else args.cache_dir, args.complex_type, args.max_edge_length)
    feat_train, feat_test = extract_features(args.method, train.X, test.X, diagrams, args.feat_args)

    if diagrams.hits or diagrams.misses:
        print(f"Diagrams: {diagrams.hits} loaded from cache, {diagrams.misses} computed")

    pred = fit_predict(args.classifier, feat_train, task_labels(train, args.task), feat_test, args.clf_args)

    out_dir = args.out_dir / f"{args.method}_{args.classifier}_{args.task}"
    out_file = out_dir / "res.txt"

    print_report(out_file, task_labels(test, args.task), pred, task_classes(test, args.task), "test")
    plot_misclassified(out_dir, out_file, test, pred, args.task)


if __name__ == "__main__":
    main()
