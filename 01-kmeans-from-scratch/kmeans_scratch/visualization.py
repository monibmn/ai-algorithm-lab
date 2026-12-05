"""Plots for the K-Means experiment (saved to disk, no GUI needed)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: works on servers and in CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_CMAP = "tab10"


def _draw_panel(ax, X, labels, centroids, title):
    """Scatter plot coloured by cluster, with centroids drawn as big X marks."""
    ax.scatter(
        X[:, 0], X[:, 1], c=labels, cmap=_CMAP, vmin=0, vmax=9,
        s=20, alpha=0.8, edgecolors="none",
    )
    if centroids is not None:
        ax.scatter(
            centroids[:, 0], centroids[:, 1], c=np.arange(len(centroids)),
            cmap=_CMAP, vmin=0, vmax=9, marker="X", s=260,
            edgecolors="black", linewidths=1.6, zorder=3,
        )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Feature 1")
    ax.grid(alpha=0.25)


def plot_cluster_comparison(
    X, y_true, ours, sklearn_result, save_path, ours_title, sklearn_title,
):
    """Three panels: ground truth | our K-Means | scikit-learn K-Means.

    ``ours`` and ``sklearn_result`` are ``(labels, centroids)`` tuples. Cluster
    ids must already be aligned so the same cluster has the same colour in all
    three panels.
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharex=True, sharey=True)
    _draw_panel(axes[0], X, y_true, None, "Ground truth (make_blobs)")
    _draw_panel(axes[1], X, ours[0], ours[1], ours_title)
    _draw_panel(axes[2], X, sklearn_result[0], sklearn_result[1], sklearn_title)
    axes[0].set_ylabel("Feature 2")
    fig.suptitle("K-Means clustering: from scratch (NumPy) vs scikit-learn", fontsize=14)
    fig.tight_layout()
    _save(fig, save_path)


def plot_elbow_and_silhouette(ks, ours, sklearn_result, save_path, chosen_k):
    """Elbow curve (inertia) next to the silhouette curve, for several k.

    ``ours`` and ``sklearn_result`` are dicts with ``"inertia"`` and
    ``"silhouette"`` lists aligned with ``ks`` (silhouette is NaN for k=1).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    ax1.plot(ks, ours["inertia"], "o-", lw=2, label="Ours (NumPy)")
    ax1.plot(ks, sklearn_result["inertia"], "x--", lw=1.5, ms=9, label="scikit-learn")
    ax1.axvline(chosen_k, color="gray", ls=":", label=f"k = {chosen_k}")
    ax1.set_title("Elbow method: inertia vs k")
    ax1.set_xlabel("Number of clusters k")
    ax1.set_ylabel("Inertia (within-cluster sum of squares)")

    ax2.plot(ks, ours["silhouette"], "o-", lw=2, label="Ours (NumPy)")
    ax2.plot(ks, sklearn_result["silhouette"], "x--", lw=1.5, ms=9, label="scikit-learn")
    best_k = ks[int(np.nanargmax(ours["silhouette"]))]
    ax2.axvline(best_k, color="green", ls=":", label=f"best silhouette: k = {best_k}")
    ax2.set_title("Silhouette score vs k")
    ax2.set_xlabel("Number of clusters k")
    ax2.set_ylabel("Mean silhouette score")

    for ax in (ax1, ax2):
        ax.set_xticks(list(ks))
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle("Choosing k: inertia alone keeps falling, silhouette gives a second opinion",
                 fontsize=13)
    fig.tight_layout()
    _save(fig, save_path)


def _save(fig, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
