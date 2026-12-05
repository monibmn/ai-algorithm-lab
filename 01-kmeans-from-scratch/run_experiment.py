"""Run the full experiment: our K-Means vs scikit-learn K-Means.

Usage
-----
    python run_experiment.py
    python run_experiment.py --n-samples 800 --n-clusters 5 --seed 7
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from kmeans_scratch import KMeans, evaluate_clustering, generate_blobs, match_clusters
from kmeans_scratch.evaluation import class_centers, max_centroid_distance
from kmeans_scratch.visualization import plot_cluster_comparison, plot_elbow_and_silhouette


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="K-Means from scratch vs scikit-learn")
    p.add_argument("--n-samples", type=int, default=600, help="number of points")
    p.add_argument("--n-clusters", type=int, default=4, help="true / chosen number of clusters")
    p.add_argument("--cluster-std", type=float, default=1.0, help="spread of every blob")
    p.add_argument("--max-k", type=int, default=10, help="largest k tested for the elbow plot")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    p.add_argument("--output-dir", type=Path, default=Path("results"), help="where to save outputs")
    return p.parse_args()


def nan_to_none(values):
    """JSON has no NaN; store undefined values (silhouette for k=1) as null."""
    return [None if np.isnan(v) else v for v in values]


def sweep_k(X, max_k, seed):
    """Fit both implementations for k = 1..max_k and record inertia/silhouette."""
    ks = list(range(1, max_k + 1))
    ours = {"inertia": [], "silhouette": []}
    ref = {"inertia": [], "silhouette": []}
    for k in ks:
        m_ours = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        m_ref = SklearnKMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        for store, model in ((ours, m_ours), (ref, m_ref)):
            store["inertia"].append(float(model.inertia_))
            # Silhouette is undefined for a single cluster.
            store["silhouette"].append(
                float(silhouette_score(X, model.labels_)) if k >= 2 else float("nan")
            )
    return ks, ours, ref


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # Stage 1: data ---------------------------------------------------------
    X, y_true = generate_blobs(args.n_samples, args.n_clusters, args.cluster_std, args.seed)
    print(f"Data: {X.shape[0]} points, {X.shape[1]} features, {args.n_clusters} true clusters")

    # Stage 2: fit both models ---------------------------------------------
    ours = KMeans(n_clusters=args.n_clusters, init="k-means++", n_init=10,
                  random_state=args.seed).fit(X)
    ref = SklearnKMeans(n_clusters=args.n_clusters, init="k-means++", n_init=10,
                        random_state=args.seed).fit(X)
    print(f"Ours:         converged={ours.converged_} in {ours.n_iter_} iterations")
    print(f"scikit-learn: converged in {ref.n_iter_} iterations")

    # Stage 3: evaluation ---------------------------------------------------
    m_ours = evaluate_clustering(X, ours.labels_, ours.cluster_centers_, y_true)
    m_ref = evaluate_clustering(X, ref.labels_, ref.cluster_centers_, y_true)
    agreement = float(adjusted_rand_score(ours.labels_, ref.labels_))
    centroid_gap = max_centroid_distance(ours.cluster_centers_, ref.cluster_centers_)

    print("\n{:<14}{:>14}{:>14}".format("Metric", "Ours", "scikit-learn"))
    print("-" * 42)
    for name, label in (("inertia", "Inertia"), ("silhouette", "Silhouette"), ("ari", "ARI")):
        print("{:<14}{:>14.4f}{:>14.4f}".format(label, m_ours[name], m_ref[name]))
    print(f"\nARI between the two clusterings : {agreement:.4f}  (1.0 = identical partitions)")
    print(f"Max distance between centroids  : {centroid_gap:.2e}")

    # Stage 4a: plot clusters ----------------------------------------------
    # Cluster ids are arbitrary, so relabel the other panels to share our colours.
    ref_map = match_clusters(ours.cluster_centers_, ref.cluster_centers_)
    true_map = match_clusters(ours.cluster_centers_,
                              class_centers(X, y_true, args.n_clusters))
    ref_centroids = np.empty_like(ref.cluster_centers_)
    ref_centroids[ref_map] = ref.cluster_centers_

    plot_cluster_comparison(
        X, true_map[y_true],
        (ours.labels_, ours.cluster_centers_),
        (ref_map[ref.labels_], ref_centroids),
        out / "clusters_comparison.png",
        ours_title=(f"Ours (NumPy)\ninertia={m_ours['inertia']:.1f} | "
                    f"silhouette={m_ours['silhouette']:.3f} | ARI={m_ours['ari']:.3f}"),
        sklearn_title=(f"scikit-learn\ninertia={m_ref['inertia']:.1f} | "
                       f"silhouette={m_ref['silhouette']:.3f} | ARI={m_ref['ari']:.3f}"),
    )

    # Stage 4b: elbow + silhouette -----------------------------------------
    ks, sweep_ours, sweep_ref = sweep_k(X, args.max_k, args.seed)
    plot_elbow_and_silhouette(ks, sweep_ours, sweep_ref,
                              out / "elbow_silhouette.png", args.n_clusters)
    best_k = ks[int(np.nanargmax(sweep_ours["silhouette"]))]
    print(f"\nBest k by silhouette (ours): {best_k}")

    # Save raw numbers so the README table is reproducible -----------------
    results = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "ours": {**m_ours, "n_iter": ours.n_iter_},
        "sklearn": {**m_ref, "n_iter": int(ref.n_iter_)},
        "agreement_ari": agreement,
        "max_centroid_distance": centroid_gap,
        "k_sweep": {
            "k": ks,
            "ours": {key: nan_to_none(v) for key, v in sweep_ours.items()},
            "sklearn": {key: nan_to_none(v) for key, v in sweep_ref.items()},
        },
        "best_k_by_silhouette": best_k,
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved plots and metrics.json to: {out.resolve()}")


if __name__ == "__main__":
    main()
