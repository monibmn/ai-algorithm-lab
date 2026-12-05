"""Evaluation metrics and helpers for comparing two clusterings."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, silhouette_score


def compute_inertia(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    """Sum of squared distances between every point and its own centroid."""
    return float(np.sum((X - centroids[labels]) ** 2))


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    y_true: np.ndarray | None = None,
) -> dict:
    """Compute the three evaluation metrics used in this project.

    * **Inertia**: within-cluster sum of squares. Lower is better, but it
      always shrinks as k grows, so it cannot choose k on its own.
    * **Silhouette score** in [-1, 1]: how cohesive and well separated the
      clusters are (internal metric, needs no ground truth). Higher is better.
    * **Adjusted Rand Index** in [-1, 1]: agreement with the true labels,
      corrected for chance. 1.0 means a perfect match (external metric).
    """
    metrics = {
        "inertia": compute_inertia(X, labels, centroids),
        "silhouette": float(silhouette_score(X, labels)),
    }
    if y_true is not None:
        metrics["ari"] = float(adjusted_rand_score(y_true, labels))
    return metrics


def class_centers(X: np.ndarray, labels: np.ndarray, n_clusters: int) -> np.ndarray:
    """Mean of the points of every label (e.g. the true centre of every blob)."""
    return np.vstack([X[labels == j].mean(axis=0) for j in range(n_clusters)])


def match_clusters(reference_centers: np.ndarray, other_centers: np.ndarray) -> np.ndarray:
    """Match the clusters of two clusterings by centroid proximity.

    Cluster ids are arbitrary: cluster 0 of one run may be cluster 2 of
    another. This solves the optimal one-to-one assignment (Hungarian
    algorithm) between two sets of centres.

    Returns
    -------
    mapping : ndarray of shape (n_clusters,)
        ``mapping[j]`` is the reference id that corresponds to cluster ``j``
        of ``other_centers``. Use it as ``mapping[labels]`` to relabel.
    """
    diff = reference_centers[:, None, :] - other_centers[None, :, :]
    cost = np.linalg.norm(diff, axis=2)  # cost[i, j]: reference i vs other j
    ref_idx, other_idx = linear_sum_assignment(cost)
    mapping = np.empty(len(other_centers), dtype=int)
    mapping[other_idx] = ref_idx
    return mapping


def max_centroid_distance(centers_a: np.ndarray, centers_b: np.ndarray) -> float:
    """Largest distance between matched centroids of two models."""
    mapping = match_clusters(centers_a, centers_b)
    aligned_b = np.empty_like(centers_b)
    aligned_b[mapping] = centers_b
    return float(np.max(np.linalg.norm(centers_a - aligned_b, axis=1)))
