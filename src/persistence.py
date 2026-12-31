"""Persistence diagram caching."""

import hashlib
import os
from functools import partial
from pathlib import Path

import gudhi
import numpy as np
from ripser import ripser
from scipy.sparse import coo_matrix
from scipy.spatial.distance import pdist, squareform

# Bump this whenever compute_diagrams changes, so old cache entries are ignored.
DIAGRAM_VERSION = 3

COMPLEX_TYPES = ["alpha", "rips"]


def compute_diagrams(points, complex_type="alpha", field=2, max_edge_length=None):
    """Diagrams on a radius scale, for alpha or Rips."""

    if complex_type == "alpha":
        st = gudhi.AlphaComplex(points=points).create_simplex_tree()
        st.compute_persistence(homology_coeff_field=field)
        # Alpha filtration values are squared radii
        return [np.sqrt(np.maximum(0, st.persistence_intervals_in_dimension(d).reshape(-1, 2))) for d in range(3)]

    if complex_type == "rips":
        thresh = max_edge_length
        if thresh is None:
            thresh = squareform(pdist(points)).max(axis=1).min()  # enclosing radius

        # Build the edge graph
        rips = gudhi.RipsComplex(points=points, max_edge_length=thresh)
        st = rips.create_simplex_tree(max_dimension=1)

        # Remove redundant edges
        st.collapse_edges()

        # Convert to a sparse matrix
        edges = [(s[0], s[1], f) for s, f in st.get_skeleton(1) if len(s) == 2]
        i, j, v = map(np.array, zip(*edges))
        graph = coo_matrix((v, (i, j)), shape=(len(points), len(points))).tocsr()

        dgms = ripser(graph, distance_matrix=True, maxdim=2, coeff=field)["dgms"]
        return [dg / 2 for dg in dgms]  # edge length -> radius

    raise ValueError(f"Unknown complex_type: {complex_type!r}")


class DiagramCache:
    """Call it with a point cloud to get its diagrams.

    Entries are keyed by the content of the cloud, so a regenerated dataset never picks up stale diagrams.
    Diagrams are also kept in memory for the current run.
    Use cache_dir=None to disable the disk cache.
    """

    def __init__(self, cache_dir=None, complex_type="alpha", max_edge_length=None, field=2, compact=False):
        if complex_type not in COMPLEX_TYPES:
            raise ValueError(f"Unknown complex_type: {complex_type!r}")

        self.complex_type = complex_type
        self.max_edge_length = max_edge_length
        self.field = field
        self.compact = compact

        if max_edge_length is not None and max_edge_length <= 0:
            raise ValueError("max_edge_length must be positive.")

        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self._memory = {}  # diagrams in RAM
        self.hits = 0  # number of diagrams loaded from disk
        self.misses = 0  # number of diagrams computed from scratch

    def _prepare(self, dgms):
        if not self.compact:
            return dgms

        dgms = [d.astype(np.float32) for d in dgms]
        return [d[d[:, 1] > d[:, 0]] for d in dgms]

    def __call__(self, points):
        key = self._key(points)
        dgms = self._lookup(key)
        if dgms is None:
            dgms = self.compute(points)
            self._store(key, dgms)
        return dgms

    def compute(self, points):
        dgms = compute_diagrams(points, self.complex_type, self.field, self.max_edge_length)
        return self._prepare(dgms)

    def _key(self, points):
        """Calculate a unique key for the point cloud."""
        h = hashlib.sha256()
        h.update(
            f"{DIAGRAM_VERSION}|{self.complex_type}|{self.field}|{self.max_edge_length}|{self.compact}|{points.dtype}|{points.shape}".encode()
        )
        h.update(np.ascontiguousarray(points).tobytes())
        return h.hexdigest()

    def _path(self, key):
        return None if self.cache_dir is None else self.cache_dir / f"{key}.npz"

    def _lookup(self, key):
        """Diagrams from memory or disk, or None if they are not cached."""
        if key not in self._memory:
            path = self._path(key)
            if path is None or not path.exists():
                return None
            with np.load(path) as data:
                self._memory[key] = [data[f"H{d}"] for d in range(3)]
            self.hits += 1
        return self._memory[key]

    def _save(self, path, dgms):
        path.parent.mkdir(exist_ok=True, parents=True)
        # Write to a temporary file first, so an interrupted run leaves no broken entry
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **{f"H{d}": dg for d, dg in enumerate(dgms)})
        tmp.replace(path)

    def _store(self, key, dgms):
        self.misses += 1
        self._memory[key] = dgms
        path = self._path(key)
        if path is not None:
            self._save(path, dgms)

    def precompute(self, clouds, pool=None):
        """Fill the cache for many clouds, computing the missing ones in the pool."""
        todo = {}
        for points in clouds:
            key = self._key(points)
            if self._lookup(key) is None:
                todo[key] = points

        func = partial(compute_diagrams, complex_type=self.complex_type, field=self.field, max_edge_length=self.max_edge_length)
        mapper = map if pool is None else pool.map
        for key, dgms in zip(todo, mapper(func, todo.values())):
            self._store(key, self._prepare(dgms))
