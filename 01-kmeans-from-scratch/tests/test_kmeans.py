"""Tests for the from-scratch K-Means implementation.

They check four kinds of things:
1. a tiny example whose answer can be computed by hand,
2. mathematical properties that must always hold,
3. agreement with scikit-learn,
4. input validation and edge cases.
"""

import numpy as np
import pytest
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import adjusted_rand_score

from kmeans_scratch import KMeans, compute_inertia, generate_blobs, match_clusters
from kmeans_scratch.kmeans import squared_distances


@pytest.fixture(scope="module")
def blobs():
    """Well-separated blobs, the same data as the main experiment."""
    return generate_blobs(n_samples=600, n_clusters=4, cluster_std=1.0, random_state=42)


# --------------------------------------------------------------------------- #
# 1. Hand-computed examples
# --------------------------------------------------------------------------- #
def test_squared_distances_known_values():
    X = np.array([[0.0, 0.0], [3.0, 4.0]])
    C = np.array([[0.0, 0.0], [3.0, 0.0]])
    expected = np.array([[0.0, 9.0], [25.0, 16.0]])
    np.testing.assert_allclose(squared_distances(X, C), expected)


def test_tiny_dataset_exact_solution():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
    model = KMeans(n_clusters=2, random_state=0).fit(X)

    centers = model.cluster_centers_[np.argsort(model.cluster_centers_[:, 0])]
    np.testing.assert_allclose(centers, [[0.0, 0.5], [10.0, 10.5]])
    # every point is 0.5 away from its centroid: 4 * 0.5^2 = 1.0
    assert model.inertia_ == pytest.approx(1.0)
    assert model.labels_[0] == model.labels_[1]
    assert model.labels_[2] == model.labels_[3]
    assert model.labels_[0] != model.labels_[2]


def test_one_cluster_is_the_global_mean(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=1, random_state=0).fit(X)
    np.testing.assert_allclose(model.cluster_centers_[0], X.mean(axis=0))


# --------------------------------------------------------------------------- #
# 2. Mathematical properties
# --------------------------------------------------------------------------- #
def test_output_shapes_and_label_range(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    assert model.cluster_centers_.shape == (4, 2)
    assert model.labels_.shape == (X.shape[0],)
    assert set(np.unique(model.labels_)) == {0, 1, 2, 3}


def test_inertia_never_increases_between_iterations(blobs):
    """Lloyd's algorithm is monotone: each step can only lower (or keep) inertia."""
    X, _ = blobs
    model = KMeans(n_clusters=4, init="random", n_init=1, random_state=3).fit(X)
    history = np.array(model.inertia_history_)
    assert len(history) >= 2
    assert np.all(np.diff(history) <= 1e-9)


def test_inertia_attribute_matches_independent_computation(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    assert model.inertia_ == pytest.approx(
        compute_inertia(X, model.labels_, model.cluster_centers_)
    )


def test_centroids_are_means_of_their_points_at_convergence(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    assert model.converged_
    for j in range(4):
        np.testing.assert_allclose(
            model.cluster_centers_[j], X[model.labels_ == j].mean(axis=0), atol=1e-2
        )


def test_every_point_is_assigned_to_its_nearest_centroid(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    nearest = np.argmin(squared_distances(X, model.cluster_centers_), axis=1)
    np.testing.assert_array_equal(model.labels_, nearest)


def test_inertia_decreases_as_k_grows(blobs):
    X, _ = blobs
    inertias = [KMeans(n_clusters=k, random_state=0).fit(X).inertia_ for k in range(1, 8)]
    assert all(a > b for a, b in zip(inertias, inertias[1:]))


def test_same_seed_gives_same_result(blobs):
    X, _ = blobs
    a = KMeans(n_clusters=4, random_state=5).fit(X)
    b = KMeans(n_clusters=4, random_state=5).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_allclose(a.cluster_centers_, b.cluster_centers_)


def test_predict_on_training_data_equals_labels(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    np.testing.assert_array_equal(model.predict(X), model.labels_)


def test_max_iter_is_respected(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, init="random", n_init=1, max_iter=1, tol=0.0,
                   random_state=0).fit(X)
    assert model.n_iter_ == 1


@pytest.mark.parametrize("init", ["random", "k-means++"])
def test_both_initialisations_recover_separated_blobs(blobs, init):
    X, y = blobs
    model = KMeans(n_clusters=4, init=init, n_init=10, random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.99


# --------------------------------------------------------------------------- #
# 3. Comparison with scikit-learn
# --------------------------------------------------------------------------- #
def test_matches_sklearn_on_separated_blobs(blobs):
    X, _ = blobs
    ours = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
    ref = SklearnKMeans(n_clusters=4, n_init=10, random_state=42).fit(X)

    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-6)
    assert adjusted_rand_score(ours.labels_, ref.labels_) == pytest.approx(1.0)

    # Cluster ids are arbitrary, so match the centroids before comparing.
    mapping = match_clusters(ref.cluster_centers_, ours.cluster_centers_)
    aligned = np.empty_like(ours.cluster_centers_)
    aligned[mapping] = ours.cluster_centers_
    np.testing.assert_allclose(aligned, ref.cluster_centers_, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_inertia_close_to_sklearn_on_overlapping_data(seed):
    """On harder data the optimum is less clear-cut; stay within 1% of sklearn."""
    X, _ = generate_blobs(n_samples=600, n_clusters=4, cluster_std=2.5, random_state=seed)
    ours = KMeans(n_clusters=4, n_init=10, random_state=seed).fit(X)
    ref = SklearnKMeans(n_clusters=4, n_init=10, random_state=seed).fit(X)
    assert ours.inertia_ <= ref.inertia_ * 1.01


# --------------------------------------------------------------------------- #
# 4. Validation and edge cases
# --------------------------------------------------------------------------- #
def test_more_clusters_than_samples_raises():
    with pytest.raises(ValueError, match="n_clusters"):
        KMeans(n_clusters=5).fit(np.zeros((3, 2)))


@pytest.mark.parametrize("bad_k", [0, -1])
def test_invalid_n_clusters_raises(bad_k):
    with pytest.raises(ValueError):
        KMeans(n_clusters=bad_k).fit(np.random.rand(10, 2))


def test_invalid_init_raises():
    with pytest.raises(ValueError, match="init"):
        KMeans(n_clusters=2, init="magic").fit(np.random.rand(10, 2))


def test_1d_input_raises():
    with pytest.raises(ValueError, match="2-D"):
        KMeans(n_clusters=2).fit(np.arange(10.0))


def test_nan_input_raises():
    X = np.random.rand(10, 2)
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        KMeans(n_clusters=2).fit(X)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        KMeans(n_clusters=2).predict(np.random.rand(5, 2))


def test_predict_with_wrong_number_of_features_raises(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, 5)))


def test_identical_points_do_not_crash():
    """Every point is the same: distances are all zero, clusters may be empty."""
    X = np.ones((20, 2))
    for init in ("random", "k-means++"):
        model = KMeans(n_clusters=3, init=init, n_init=2, random_state=0).fit(X)
        assert model.inertia_ == pytest.approx(0.0)
        assert model.labels_.shape == (20,)


def test_empty_cluster_is_reseeded():
    """An empty cluster must be moved to the worst-represented point, not left dead."""
    X = np.vstack([np.zeros((5, 2)), np.full((5, 2), 10.0)])
    centroids = np.zeros((2, 2))  # both centroids start on the first group
    labels = np.zeros(10, dtype=int)  # so everything is assigned to cluster 0
    nearest_sq_dist = squared_distances(X, centroids).min(axis=1)

    model = KMeans(n_clusters=2)
    updated = model._update_centroids(X, labels, centroids, nearest_sq_dist)

    # Cluster 1 was empty -> it jumps to a farthest point instead of staying at 0.
    np.testing.assert_allclose(updated[1], [10.0, 10.0])
