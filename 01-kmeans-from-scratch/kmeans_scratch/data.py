"""Synthetic data generation. No dataset download is needed."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs


def generate_blobs(
    n_samples: int = 600,
    n_clusters: int = 4,
    cluster_std: float = 1.0,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 2-D Gaussian blobs.

    Returns
    -------
    X : ndarray of shape (n_samples, 2)
        The points.
    y_true : ndarray of shape (n_samples,)
        The ground-truth cluster id of every point. It is never given to the
        algorithm; it is only used for evaluation (ARI) and plotting.
    """
    X, y_true = make_blobs(
        n_samples=n_samples,
        n_features=2,
        centers=n_clusters,
        cluster_std=cluster_std,
        random_state=random_state,
    )
    return X, y_true
