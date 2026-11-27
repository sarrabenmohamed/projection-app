"""A quick read on how faithful a layout is, to compare settings and methods."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

MAX_POINTS = 1500  # keeps the check to milliseconds on large datasets


def neighbour_overlap(vectors: np.ndarray, coords: np.ndarray, metric: str, k: int = 10) -> float:
    """Mean share of each point's k nearest neighbours in the embedding space
    that are also among its k nearest in the layout (1 = every neighbourhood
    kept). Large datasets are judged on a fixed random sample of the points."""
    n = len(vectors)
    k = min(k, n - 1)
    if k < 1:
        return 1.0
    if n > MAX_POINTS:
        sample = np.random.default_rng(0).choice(n, MAX_POINTS, replace=False)
        vectors, coords, k = vectors[sample], coords[sample], min(k, MAX_POINTS - 1)

    def neighbours(data, data_metric):
        return NearestNeighbors(n_neighbors=k + 1, metric=data_metric).fit(data).kneighbors(data, return_distance=False)[:, 1:]

    original, layout = neighbours(vectors, metric), neighbours(coords, "euclidean")
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(original, layout)]))
