from pathlib import Path

import numpy as np

from sampler import SAMPLERS, sample_shape

CLASSES = list(SAMPLERS)
OUT = Path("datasets")
OUT.mkdir(exist_ok=True)


def random_params(shape, rng):
    """
    Draw random shape parameters while avoiding near-degenerate cases.
    Overall size is removed by normalization, so the main size is fixed to 1.
    """

    U = rng.uniform

    if shape == "line":
        return {"length": 1.0}
    if shape in ("circle", "disk", "ball", "sphere"):
        return {"radius": 1.0}
    if shape == "cube":
        return {"side_length": 1.0}
    if shape == "potato":
        return {"radius": 1.0, "elongation": U(1.5, 3.0)}
    if shape == "torus":
        return {"R": 1.0, "r": U(0.2, 0.8)}
    if shape == "annulus":
        return {"R": 1.0, "r": U(0.2, 0.8)}
    if shape == "pyramid":
        base = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [-0.5, -np.sqrt(3) / 2, 0.0]])
        base[:, :2] += U(-0.2, 0.2, (3, 2))
        apex = np.array([U(-0.3, 0.3), U(-0.3, 0.3), U(1.0, 2.0)])
        return {"apex": apex, "base": base}
    if shape == "ellipsoid":
        return {"equatorial_radius": 1.0, "polar_radius": U(1.5, 3.0)}
    if shape == "mobius_strip":
        return {"radius": 1.0, "half_width": U(0.2, 0.8)}
    if shape == "cylinder":
        return {"radius": 1.0, "height": U(1.0, 4.0)}
    if shape == "figure_eight":
        return {"scale": 1.0}
    if shape == "hollow_sphere":
        return {"radius": 1.0, "alpha": U(np.pi / 6, np.pi / 2)}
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

    return {
        "X": np.array(X, dtype=np.float32)[order],
        "y": np.array(y)[order],
        "noise": np.array(noise)[order],
        "params": np.array(params, dtype=object)[order],
        "classes": np.array(CLASSES),
    }


if __name__ == "__main__":
    splits = {"train": (200, 1), "val": (50, 2), "test": (50, 3)}

    for name, (n_per_class, seed) in splits.items():
        data = make_split(n_per_class, n_points=500, max_noise=0.02, seed=seed)
        np.savez_compressed(f"{OUT}/{name}.npz", **data)
        print(name, data["X"].shape)

    # To load: d = np.load("...", allow_pickle=True)
