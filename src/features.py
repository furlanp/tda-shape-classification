"""Feature extractors: point cloud in, feature vector out.

To add one, subclass FeatureExtractor, implement `extract` (and `fit` if
something must be estimated from the training set), and add it to FEATURES.
"""

from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import ndtr

from ball_dictionary import SIZES, betti_numbers_while_growing, nearest_distance
from betti_alpha import count_bars


def finite(dg):
    return dg[np.isfinite(dg[:, 1])]


def radial_distances(points):
    """Distance of each point from the centroid, scaled to [0, 1]."""
    r = np.linalg.norm(points - points.mean(axis=0), axis=1)
    r_max = r.max()
    return r / r_max if r_max > 0 else r


class FeatureExtractor(ABC):
    def __init__(self, diagrams):
        self.diagrams = diagrams  # callable: point cloud -> [H0, H1, H2]

    def fit(self, clouds):
        """Estimate parameters from the training clouds. Does nothing by default."""
        return self

    @abstractmethod
    def extract(self, points) -> np.ndarray:
        """Return the 1D feature vector of one point cloud."""

    def transform(self, clouds) -> np.ndarray:
        return np.array([self.extract(x) for x in clouds])


class D2Histogram(FeatureExtractor):
    """Fraction of point pairs falling in each distance bin."""

    def __init__(self, diagrams, n_bins=64, q=0.999):
        super().__init__(diagrams)
        self.max_dist = 4.0  # default
        self.n_bins = n_bins
        self.q = q

    def fit(self, clouds):
        self.max_dist = max(np.quantile(pdist(x), self.q) for x in clouds)
        return self

    def extract(self, points):
        d = np.minimum(pdist(points), self.max_dist)  # large distances go in the last bin
        counts, _ = np.histogram(d, bins=self.n_bins, range=(0, self.max_dist))
        return counts / counts.sum()


class RadialHistogram(FeatureExtractor):
    """Fraction of points in each distance shell around the centroid."""

    def __init__(self, diagrams, n_bins=64):
        super().__init__(diagrams)
        self.n_bins = n_bins

    def extract(self, points):
        hist, _ = np.histogram(radial_distances(points), bins=self.n_bins, range=(0, 1))
        return hist / len(points)


class PersistenceStatistics(FeatureExtractor):
    """8 statistics for each homology dimension H0, H1, H2.

    Statistics:
        - number of finite bars
        - number of infinite bars
        - mean lifetime
        - std of lifetimes
        - max lifetime
        - median lifetime
        - sum of lifetimes
        - persistent entropy (https://www.emergentmind.com/topics/persistent-entropy)
    """

    def extract(self, points):
        features = []

        for dg in self.diagrams(points):
            n_infinite = np.isinf(dg[:, 1]).sum()
            finite = dg[np.isfinite(dg[:, 1])]
            lifetimes = finite[:, 1] - finite[:, 0]

            if len(lifetimes) == 0:
                features.extend([0.0, n_infinite] + [0.0] * 6)
                continue

            total = lifetimes.sum()
            if total > 0:
                probabilities = lifetimes / total
                entropy = -np.sum(probabilities * np.log(probabilities))
            else:
                entropy = 0.0

            features.extend(
                [
                    len(lifetimes),
                    n_infinite,
                    lifetimes.mean(),
                    lifetimes.std(),
                    lifetimes.max(),
                    np.median(lifetimes),
                    total,
                    entropy,
                ]
            )

        return np.array(features)


class BettiCurves(FeatureExtractor):
    """Betti numbers of H0, H1, H2 sampled on a common grid of times."""

    def __init__(self, diagrams, n_times=64):
        super().__init__(diagrams)
        self.diagrams = diagrams
        self.n_times = n_times
        self.times = None

    def fit(self, clouds):
        max_death = max(
            (dg[np.isfinite(dg[:, 1]), 1].max() for x in clouds for dg in self.diagrams(x) if np.any(np.isfinite(dg[:, 1]))),
            default=1.0,
        )
        self.times = np.linspace(0, max_death, self.n_times)
        return self

    def extract(self, points):
        if self.times is None:
            raise RuntimeError("Call fit() before extract().")

        curves = []

        for dg in self.diagrams(points):
            if len(dg) == 0:
                curves.extend(np.zeros(len(self.times)))
                continue

            # broadcasting allows fast comparison
            alive = (dg[:, 0, None] <= self.times) & (self.times < dg[:, 1, None])
            curves.extend(alive.sum(axis=0))

        return np.asarray(curves)


class PersistenceImages(FeatureExtractor):
    """One image per homology dimension, flattened and concatenated.

    resolution: pixels per axis.
    sigma: Gaussian width, in units of persistence pixels.
    """

    def __init__(self, diagrams, resolution=20, sigma=1.0):
        self.diagrams = diagrams
        self.resolution = resolution
        self.sigma = sigma

    @staticmethod
    def birth_persistence(dg, spread_small=True):
        """(birth, death) -> (birth, death - birth), infinite points dropped."""
        dg = dg[np.isfinite(dg[:, 1])]
        if spread_small:
            return np.column_stack([dg[:, 0], np.sqrt(dg[:, 1] - dg[:, 0])])
        return np.column_stack([dg[:, 0], dg[:, 1] - dg[:, 0]])

    @staticmethod
    def pixel_mass(centers, edges, sigma):
        """Mass of a 1D Gaussian at each center falling in each bin: (n_points, n_bins)."""
        return np.diff(ndtr((edges[None, :] - centers[:, None]) / sigma), axis=1)

    def fit(self, clouds):
        """Choose a common grid for every homology dimension from the training set."""
        all_dgms = [self.diagrams(x) for x in clouds]
        self.grids = []

        for d in range(3):
            pts = np.vstack([self.birth_persistence(dgms[d]) for dgms in all_dgms])  # pool pts from all clouds
            if len(pts) == 0:
                pts = np.array([[0.0, 1.0]])

            b, p = pts.T
            p_max = p.max()
            # p_max / resolution is roughly the height of one pixel; self.sigma is measured in pixels
            sigma = self.sigma * p_max / self.resolution
            p_edges = np.linspace(0, p_max + 3 * sigma, self.resolution + 1)

            # If all births coincide (H0 of unweighted filtrations), use a single column
            if np.ptp(b) < 1e-12:
                b_edges = None
            else:
                b_edges = np.linspace(b.min() - 3 * sigma, b.max() + 3 * sigma, self.resolution + 1)

            self.grids.append((b_edges, p_edges, sigma, p_max))

        # scale each homology group by one constant learned from the training set
        all_imgs = [self.images(x) for x in clouds]
        self.scales = [max(imgs[d].max() for imgs in all_imgs) or 1.0 for d in range(3)]

        return self

    def images(self, points):
        """List of 2D images for H0, H1, H2. Rows: persistence, columns: birth."""
        images = []

        for dg, (b_edges, p_edges, sigma, p_max) in zip(self.diagrams(points), self.grids):
            b, p = self.birth_persistence(dg).T
            weight = np.clip(p / p_max, 0, 1)  # noise near the diagonal counts less

            # how much of a point's blob falls into each pixel along each axis?
            mass_p = self.pixel_mass(p, p_edges, sigma)
            mass_b = np.ones((len(b), 1)) if b_edges is None else self.pixel_mass(b, b_edges, sigma)

            images.append((weight[:, None] * mass_p).T @ mass_b)

        return images

    def extract(self, points):
        return np.concatenate([img.ravel() / s for img, s in zip(self.images(points), self.scales)])


class PersistenceSilhouette(FeatureExtractor):
    """One silhouette for each homology group. Check: https://www.emergentmind.com/topics/persistence-silhouettes."""

    def __init__(self, diagrams, n_times=64, p=2.0):
        super().__init__(diagrams)
        self.diagrams = diagrams
        self.n_times = n_times
        self.p = p
        self.times = None

    def fit(self, clouds):
        all_dgms = [self.diagrams(x) for x in clouds]
        self.times = []
        for d in range(3):
            deaths = np.concatenate([finite(dgms[d])[:, 1] for dgms in all_dgms])
            self.times.append(np.linspace(0, deaths.max() if len(deaths) else 1.0, self.n_times))
        return self

    def extract(self, points):
        if self.times is None:
            raise RuntimeError("Call fit() before extract().")

        features = []

        for dg, times in zip(self.diagrams(points), self.times):
            b, d = finite(dg).T
            w = (d - b) ** self.p
            A = np.maximum(np.minimum(times[:, None] - b, d - times[:, None]), 0)
            total = w.sum()
            features.append(A @ w / total if total > 0 else np.zeros(self.n_times))

        return np.concatenate(features)


class RadialPersistence(FeatureExtractor):
    """Remove central balls of increasing radius and vectorize the diagrams of what is left."""

    def __init__(self, diagrams, inner="stats", n_radii=10, max_radius=0.9, **inner_args):
        super().__init__(diagrams)

        def safe_diagrams(points):
            if len(points) < 2:  # (almost) everything was removed
                return [np.empty((0, 2)) for _ in range(3)]  # empty PDs
            return diagrams(points)

        self.radii = np.linspace(0, max_radius, n_radii)
        self.inner = [FEATURES[inner](safe_diagrams, **inner_args) for _ in self.radii]  # one per radius

    @staticmethod
    def remove_ball(points, radius):
        if radius <= 0:
            return points
        return points[radial_distances(points) >= radius]

    def fit(self, clouds):
        for radius, extractor in zip(self.radii, self.inner):
            extractor.fit([self.remove_ball(x, radius) for x in clouds])
        return self

    def extract(self, points):
        return np.concatenate([ex.extract(self.remove_ball(points, r)) for r, ex in zip(self.radii, self.inner)])


class StatsWithRadialCounts(PersistenceStatistics):
    """Persistence statistics of the original cloud, followed by point counts after each ball removal."""

    def __init__(self, diagrams, n_radii=10, max_radius=0.9):
        super().__init__(diagrams)
        self.radii = np.linspace(0, max_radius, n_radii)

    def extract(self, points):
        stats = super().extract(points)
        distances = radial_distances(points)
        counts = [np.count_nonzero(distances >= r) for r in self.radii]
        return np.concatenate([stats, counts])


class BettiNumbers(FeatureExtractor):
    """[b0, b1, b2]: only the long bars are counted (rule in betti_alpha.py)."""

    def extract(self, points):
        return np.array(count_bars(self.diagrams(points), points))


class BettiStory(FeatureExtractor):
    """Betti numbers after removing balls of growing size (ball_dictionary.py), then the distance of the nearest points.

    The first 3 numbers are the Betti numbers of the full cloud. 0, 0, 0 means that almost no points were left.
    """

    def extract(self, points):
        bettis = np.zeros((len(SIZES), 3))
        found = betti_numbers_while_growing(points, lambda rest: count_bars(self.diagrams.compute(rest), rest))
        bettis[: len(found)] = found
        return np.append(bettis.ravel(), nearest_distance(points))


# name -> builder(args, diagrams)
FEATURES = {
    "d2": D2Histogram,
    "radial_hist": RadialHistogram,
    "stats": PersistenceStatistics,
    "curves": BettiCurves,
    "images": PersistenceImages,
    "silh": PersistenceSilhouette,
    "radial": RadialPersistence,
    "stats_counts": StatsWithRadialCounts,
    "betti": BettiNumbers,
    "story": BettiStory,
}
