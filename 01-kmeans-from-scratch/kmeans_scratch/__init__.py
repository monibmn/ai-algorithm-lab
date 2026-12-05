"""K-Means from scratch with NumPy, compared against scikit-learn."""

from .data import generate_blobs
from .evaluation import compute_inertia, evaluate_clustering, match_clusters
from .kmeans import KMeans

__all__ = [
    "KMeans",
    "generate_blobs",
    "compute_inertia",
    "evaluate_clustering",
    "match_clusters",
]
