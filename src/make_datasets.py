import argparse
from pathlib import Path

import numpy as np

from sampler import BETTI_NUMBERS, SAMPLERS, sample_shape

CLASSES = list(SAMPLERS)
BETTI_BY_CLASS = np.array([BETTI_NUMBERS[shape] for shape in CLASSES])
HOMOLOGY_CLASSES, HOMOLOGY_LABELS = np.unique(BETTI_BY_CLASS, axis=0, return_inverse=True)


def random_params(shape, rng):
    """
    Draw random shape parameters while avoiding near-degenerate cases.
    Overall size is removed by RMS normalization.
    """

    U = rng.uniform

    if shape == "line":
        return {"length": 1.0}
    if shape in ("circle", "disk", "ball", "sphere"):
        return {"radius": 1.0}
    if shape in ("cube", "cube_surface", "square_outline"):
        return {"side_length": 1.0}
    if shape == "solid_ellipsoid":
        return {"radius": 1.0, "elongation": U(1.5, 3.0)}
    if shape in ("torus", "solid_torus"):
        return {"R": 1.0, "r": U(0.25, 0.65)}
    if shape == "annulus":
        return {"R": 1.0, "r": U(0.25, 0.75)}
    if shape in ("pyramid", "pyramid_surface"):
        base = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [-0.5, -np.sqrt(3) / 2, 0.0]])
        base[:, :2] += U(-0.2, 0.2, (3, 2))
        apex = np.array([U(-0.3, 0.3), U(-0.3, 0.3), U(1.0, 2.0)])
        return {"apex": apex, "base": base}
    if shape == "ellipsoid":
        return {"equatorial_radius": 1.0, "polar_radius": U(1.5, 3.0)}
    if shape == "mobius_strip":
        return {"radius": 1.0, "half_width": U(0.2, 0.8)}
    if shape in ("cylinder", "cylinder_surface", "open_tube"):
        return {"radius": 1.0, "height": U(1.0, 4.0)}
    if shape == "figure_eight":
        return {"scale": 1.0}
    if shape == "punctured_sphere":
        return {"radius": 1.0, "alpha": U(np.pi / 6, np.pi / 2)}
    if shape == "disk_two_holes":
        return {"r": 1.0, "r1": U(0.18, 0.36), "r2": U(0.18, 0.36)}
    if shape == "punctured_torus":
        return {"R": 1.0, "r": U(0.25, 0.65), "alpha": U(0.35 * np.pi, 0.65 * np.pi), "phi0": U(0, 2 * np.pi)}
    if shape == "elliptical_torus":
        t = U(0.25, 0.65)  # characteristic tube radius
        q = U(1.25, 1.6)  # aspect ratio
        a, b = t * np.sqrt(q), t / np.sqrt(q)
        if rng.random() < 0.5:
            a, b = b, a
        return {"R": 1.0, "a": a, "b": b}
    if shape == "square_torus":
        t = U(0.25, 0.65)
        l = (1 - t) / (1 + t)
        w = (1 - l) / 2
        return {"L": 1.0, "l": l, "h": w * U(0.8, 1.25)}
    if shape == "sphere_two_loops":
        return {"R": 1.0, "r1": U(0.35, 0.85), "r2": U(0.35, 0.85)}
    raise ValueError(f"Unknown shape: {shape}")


def normalize(points):
    """Center the cloud and scale it to unit RMS distance from the centroid."""
    points = points - points.mean(axis=0)
    return points / np.sqrt(np.mean(np.sum(points**2, axis=1)))


def make_split(n_per_class, n_points, max_noise, seed):
    rng = np.random.default_rng(seed)
    X, y, noise, params = [], [], [], []

    for label, shape in enumerate(CLASSES):
        for _ in range(n_per_class):
            p = random_params(shape, rng)
            sigma = rng.uniform(0, max_noise)  # sample noise level
            pts = sample_shape(shape, n_points, p, rng, noise_std=sigma)

            X.append(normalize(pts))
            y.append(label)
            noise.append(sigma)
            params.append(p)

    order = rng.permutation(len(y))  # shuffle

    y = np.array(y)[order]

    return {
        "X": np.array(X, dtype=np.float32)[order],
        "y": y,
        "y_homology": HOMOLOGY_LABELS[y],
        "betti": BETTI_BY_CLASS[y],
        "noise": np.array(noise)[order],
        "params": np.array(params, dtype=object)[order],
        "classes": np.array(CLASSES),
        "homology_classes": HOMOLOGY_CLASSES,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_points", type=int, default=500)
    parser.add_argument("--max_noise", type=float, default=0.02)
    parser.add_argument("--out_dir", type=str, default="datasets")
    parser.add_argument("--train_size", type=int, default=200, help="Train instances per shape.")
    parser.add_argument("--val_size", type=int, default=50, help="Val instances per shape.")
    parser.add_argument("--test_size", type=int, default=50, help="Test instances per shape.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = {"train": (args.train_size, args.seed + 1), "val": (args.val_size, args.seed + 2), "test": (args.test_size, args.seed + 3)}

    for name, (n_per_class, seed) in splits.items():
        data = make_split(n_per_class, n_points=args.n_points, max_noise=args.max_noise, seed=seed)
        np.savez_compressed(out_dir / f"{name}.npz", **data)
        print(name, data["X"].shape)

    # To load: d = np.load("...", allow_pickle=True)
