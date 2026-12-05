"""K-Means clustering implemented from scratch with NumPy.

The implementation follows Lloyd's algorithm. The five classic steps are
marked in the code so the file can be read top to bottom:

1. Choose initial centroids
2. Compute the distance from every point to every centroid
3. Assign every point to its nearest centroid
4. Recompute each centroid as the mean of its assigned points
5. Repeat until convergence or until ``max_iter`` is reached
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["KMeans", "squared_distances"]


def squared_distances(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every point and every centroid.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    centroids : ndarray of shape (n_clusters, n_features)

    Returns
    -------
    ndarray of shape (n_samples, n_clusters)
        ``out[i, j] = ||X[i] - centroids[j]||^2``
    """
    # Broadcasting: (n, 1, d) - (1, k, d) -> (n, k, d)
    diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    return np.sum(diff**2, axis=2)


@dataclass
class _Run:
    """Result of a single K-Means run (one initialisation)."""

    centroids: np.ndarray
    labels: np.ndarray
    inertia: float
    n_iter: int
    converged: bool
    inertia_history: list


class KMeans:
    """K-Means clustering (Lloyd's algorithm) using only NumPy.

    The public API mirrors ``sklearn.cluster.KMeans`` so the two can be
    swapped in experiments.

    Parameters
    ----------
    n_clusters : int, default=4
        Number of clusters (and centroids) to find.
    init : {"k-means++", "random"}, default="k-means++"
        How the initial centroids are chosen.

        * ``"random"``: pick ``n_clusters`` distinct data points uniformly.
        * ``"k-means++"``: pick points one by one, with probability
          proportional to the squared distance to the nearest centroid already
          chosen. This spreads the starting centroids out and usually gives
          better and more stable results.
    n_init : int, default=10
        Number of independent runs. The run with the lowest inertia is kept,
        because K-Means only finds a *local* optimum.
    max_iter : int, default=300
        Maximum number of iterations per run.
    tol : float, default=1e-4
        Relative tolerance. A run has converged when the squared movement of
        the centroids is smaller than ``tol * mean(var(X, axis=0))``. Scaling
        by the data variance makes the threshold independent of data units.
    random_state : int or None, default=None
        Seed for reproducible results.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
    labels_ : ndarray of shape (n_samples,)
    inertia_ : float
        Sum of squared distances of samples to their closest centroid.
    n_iter_ : int
        Iterations used by the best run.
    converged_ : bool
        Whether the best run stopped because of ``tol`` (not ``max_iter``).
    inertia_history_ : list of float
        Inertia after every iteration of the best run (never increases).
    """

    _VALID_INITS = ("k-means++", "random")

    def __init__(
        self,
        n_clusters: int = 4,
        *,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> "KMeans":
        """Run K-Means ``n_init`` times and keep the best result."""
        self._validate_params()
        X = self._validate_X(X)
        if X.shape[0] < self.n_clusters:
            raise ValueError(
                f"n_samples={X.shape[0]} must be >= n_clusters={self.n_clusters}."
            )

        rng = np.random.default_rng(self.random_state)
        tol_abs = self.tol * float(np.mean(np.var(X, axis=0)))

        best: _Run | None = None
        for _ in range(self.n_init):
            run = self._lloyd(X, rng, tol_abs)
            if best is None or run.inertia < best.inertia:
                best = run

        assert best is not None  # n_init >= 1 is validated above
        self.cluster_centers_ = best.centroids
        self.labels_ = best.labels
        self.inertia_ = best.inertia
        self.n_iter_ = best.n_iter
        self.converged_ = best.converged
        self.inertia_history_ = best.inertia_history
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign new points to the closest learned centroid."""
        self._check_is_fitted()
        X = self._validate_X(X)
        if X.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} features, but KMeans was fitted with "
                f"{self.cluster_centers_.shape[1]}."
            )
        return np.argmin(squared_distances(X, self.cluster_centers_), axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit the model and return the cluster label of every sample."""
        return self.fit(X).labels_

    # ------------------------------------------------------------------ #
    # Lloyd's algorithm (one run)
    # ------------------------------------------------------------------ #
    def _lloyd(self, X: np.ndarray, rng: np.random.Generator, tol_abs: float) -> _Run:
        n_samples = X.shape[0]
        rows = np.arange(n_samples)

        # Step 1: choose initial centroids
        centroids = self._init_centroids(X, rng)

        history: list = []
        converged = False
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            # Step 2: distance from every point to every centroid
            sq_dist = squared_distances(X, centroids)

            # Step 3: assign every point to its nearest centroid
            labels = np.argmin(sq_dist, axis=1)
            nearest_sq_dist = sq_dist[rows, labels]
            history.append(float(nearest_sq_dist.sum()))

            # Step 4: move every centroid to the mean of its points
            new_centroids = self._update_centroids(X, labels, centroids, nearest_sq_dist)

            # Step 5: stop when the centroids barely move
            shift = float(np.sum((new_centroids - centroids) ** 2))
            centroids = new_centroids
            if shift <= tol_abs:
                converged = True
                break

        # The centroids moved in the last update, so assign once more to make
        # `labels` and `inertia` consistent with the final centroids.
        sq_dist = squared_distances(X, centroids)
        labels = np.argmin(sq_dist, axis=1)
        inertia = float(sq_dist[rows, labels].sum())
        history.append(inertia)

        return _Run(centroids, labels, inertia, n_iter, converged, history)

    # ------------------------------------------------------------------ #
    # Step 1: initialisation
    # ------------------------------------------------------------------ #
    def _init_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_samples, n_features = X.shape

        if self.init == "random":
            idx = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[idx].copy()

        # k-means++: the first centroid is uniform, every next one is sampled
        # with probability proportional to D(x)^2, the squared distance to the
        # closest centroid chosen so far.
        centroids = np.empty((self.n_clusters, n_features))
        centroids[0] = X[rng.integers(n_samples)]
        closest_sq = squared_distances(X, centroids[:1]).ravel()
        for i in range(1, self.n_clusters):
            total = closest_sq.sum()
            if total <= 0:  # every point coincides with a chosen centroid
                idx = rng.integers(n_samples)
            else:
                idx = rng.choice(n_samples, p=closest_sq / total)
            centroids[i] = X[idx]
            new_sq = squared_distances(X, centroids[i : i + 1]).ravel()
            closest_sq = np.minimum(closest_sq, new_sq)
        return centroids

    # ------------------------------------------------------------------ #
    # Step 4: centroid update
    # ------------------------------------------------------------------ #
    def _update_centroids(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        old_centroids: np.ndarray,
        nearest_sq_dist: np.ndarray,
    ) -> np.ndarray:
        new_centroids = old_centroids.copy()
        counts = np.bincount(labels, minlength=self.n_clusters)

        for j in range(self.n_clusters):
            if counts[j] > 0:
                new_centroids[j] = X[labels == j].mean(axis=0)

        # A cluster can end up empty. Re-seed each empty cluster with the
        # points that are currently worst represented (farthest from their
        # centroid), instead of leaving a dead centroid behind.
        empty = np.flatnonzero(counts == 0)
        if empty.size > 0:
            farthest = np.argsort(nearest_sq_dist)[::-1][: empty.size]
            new_centroids[empty] = X[farthest]

        return new_centroids

    # ------------------------------------------------------------------ #
    # Validation helpers
    # ------------------------------------------------------------------ #
    def _validate_params(self) -> None:
        if not isinstance(self.n_clusters, (int, np.integer)) or self.n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")
        if self.init not in self._VALID_INITS:
            raise ValueError(f"init must be one of {self._VALID_INITS}, got {self.init!r}.")
        if self.n_init < 1:
            raise ValueError("n_init must be >= 1.")
        if self.max_iter < 1:
            raise ValueError("max_iter must be >= 1.")
        if self.tol < 0:
            raise ValueError("tol must be >= 0.")

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array of shape (n_samples, n_features).")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinity.")
        return X

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("This KMeans instance is not fitted yet. Call fit() first.")
