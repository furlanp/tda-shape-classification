"""betti_alpha.py: Betti numbers from the bars of an alpha complex. The rule needs no training."""
import gudhi
import numpy as np

K1 = 4.0      # H1 cutoff for death / birth
K2 = 2.0      # H2 cutoff for death / birth


def count_bars(bars, points):
    """[b0, b1, b2] from the bars of the cloud. bars[k] = array of (birth, death) in dimension k, as ball radii."""
    # b0: the 10 longest H0 bars. The infinite bar is cut at half of the cloud's radius. That is the
    # same place as in betti.py: alpha measures ball radius r, Rips measures distance = 2r.
    cut = np.linalg.norm(points - points.mean(axis=0), axis=1).max() / 2
    d0 = np.sort(np.minimum(bars[0][:, 1], cut))[::-1][:10]
    b0 = int(np.argmax(d0[:-1] / np.maximum(d0[1:], 1e-12))) + 1

    b1, b2 = (int(np.sum(bars[k][:, 1] > ratio * bars[k][:, 0])) for k, ratio in ((1, K1), (2, K2)))
    return [b0, b1, b2]


def betti_alpha(points):
    """Returns ([b0, b1, b2], bars)."""
    # gudhi: point cloud -> alpha complex -> persistence with Z2 coefficients (its default is Z11)
    tree = gudhi.AlphaComplex(points=points).create_simplex_tree(output_squared_values=False)
    tree.compute_persistence(homology_coeff_field=2)
    bars = [tree.persistence_intervals_in_dimension(k).reshape(-1, 2) for k in range(3)]
    return count_bars(bars, points), bars
