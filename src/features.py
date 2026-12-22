"""Feature extractors: point cloud in, feature vector out.

To add one, subclass FeatureExtractor, implement `extract` (and `fit` if
something must be estimated from the training set), and add it to FEATURES.
"""

from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial.distance import pdist


class FeatureExtractor(ABC):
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

    def __init__(self, n_bins=64, q=0.999):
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

    def __init__(self, diagrams):
        self.diagrams = diagrams  # callable: point cloud -> [H0, H1, H2]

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
    """Betti numbers of H0, H1, H2 sampled on a common grid of radii."""

    def __init__(self, diagrams, n_radii=64):
        self.diagrams = diagrams
        self.n_radii = n_radii
        self.radii = None

    def fit(self, clouds):
        max_death = max(
            (dg[np.isfinite(dg[:, 1]), 1].max() for x in clouds for dg in self.diagrams(x) if np.any(np.isfinite(dg[:, 1]))),
            default=1.0,
        )
        self.radii = np.linspace(0, max_death, self.n_radii)
        return self

    def extract(self, points):
        if self.radii is None:
            raise RuntimeError("Call fit() before extract().")

        curves = []

        for dg in self.diagrams(points):
            if len(dg) == 0:
                curves.extend(np.zeros(len(self.radii)))
                continue

            # broadcasting allows fast comparison
            alive = (dg[:, 0, None] <= self.radii) & (self.radii < dg[:, 1, None])
            curves.extend(alive.sum(axis=0))

        return np.asarray(curves)


# name -> builder(args, diagrams)
FEATURES = {
    "d2": lambda args, diagrams: D2Histogram(args.n_bins),
    "stats": lambda args, diagrams: PersistenceStatistics(diagrams),
    "curves": lambda args, diagrams: BettiCurves(diagrams, args.n_radii),
}
