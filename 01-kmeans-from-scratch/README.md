# 01 · K-Means from Scratch (NumPy) vs scikit-learn

A clean, readable implementation of **K-Means clustering (Lloyd's algorithm)** using only NumPy,
validated against `sklearn.cluster.KMeans` on synthetic data.

![Cluster comparison](results/clusters_comparison.png)

## What this project does

1. **Generates data** – 600 points in 4 Gaussian blobs with `sklearn.datasets.make_blobs` (nothing to download).
2. **Implements K-Means from scratch** – the five classic steps, in plain NumPy.
3. **Evaluates** the result with three metrics: Inertia, Silhouette score, and Adjusted Rand Index.
4. **Visualises** the clusters + centroids, and an Elbow plot checked against the silhouette score.
5. **Compares** everything against scikit-learn, and **tests** the implementation with `pytest`.

## Quick start

```bash
git clone https://github.com/monibmn/ai-algorithm-lab.git
cd ai-algorithm-lab/01-kmeans-from-scratch

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_experiment.py     # runs the experiment, writes plots + metrics to results/
python -m pytest             # runs the test suite
```

Optional arguments: `python run_experiment.py --n-samples 800 --n-clusters 5 --cluster-std 1.5 --seed 7`

Using the class directly (the API mirrors scikit-learn):

```python
from kmeans_scratch import KMeans, generate_blobs

X, y_true = generate_blobs(n_samples=600, n_clusters=4, random_state=42)
model = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42).fit(X)

print(model.cluster_centers_)   # (4, 2) centroids
print(model.labels_[:10])       # cluster id of the first 10 points
print(model.inertia_)           # within-cluster sum of squares
print(model.predict([[0, 0]]))  # assign new points
```

## The algorithm in five steps

| # | Step | Where in the code |
|---|------|-------------------|
| 1 | Choose initial centroids (random points or **k-means++**) | `KMeans._init_centroids` |
| 2 | Compute the distance from every point to every centroid | `squared_distances` |
| 3 | Assign every point to its nearest centroid | `np.argmin(...)` in `KMeans._lloyd` |
| 4 | Move each centroid to the mean of its points | `KMeans._update_centroids` |
| 5 | Repeat until the centroids stop moving (or `max_iter`) | the loop in `KMeans._lloyd` |

Implementation details worth knowing:

- **k-means++ initialisation** spreads the starting centroids apart, which gives better and more stable solutions than purely random starts. Plain random init is also available (`init="random"`).
- **`n_init` restarts** – K-Means only finds a *local* optimum, so the algorithm runs several times and keeps the run with the lowest inertia.
- **Scale-aware tolerance** – convergence is declared when the squared centroid movement is below `tol × mean(var(X))`, so the threshold does not depend on the units of your data.
- **Empty clusters** are re-seeded with the points that are worst represented, instead of leaving a dead centroid.
- Distances are computed with NumPy broadcasting (no Python loop over points).

## Results

Seed `42`, 600 points, k = 4. Reproduce with `python run_experiment.py`.

| Metric | Ours (NumPy) | scikit-learn | Meaning |
|--------|-------------:|-------------:|---------|
| Inertia | 1160.27 | 1160.27 | Sum of squared distances to the centroids (lower = tighter) |
| Silhouette | 0.788 | 0.788 | Cohesion vs. separation, in [-1, 1] (higher = better) |
| ARI | 0.996 | 0.996 | Agreement with the true labels (1.0 = perfect) |
| Iterations | 2 | 2 | |

- The two implementations produce **identical partitions** (ARI between them = 1.0) and centroids that match to ~1e-14.
- ARI is 0.996 rather than 1.0 because **1 of 600** points lies closer to a neighbouring centroid than to the centroid of the blob it was generated from. K-Means assigns purely by distance, so it cannot recover such a point, and scikit-learn makes the same call.

### Choosing k: Elbow plot + Silhouette

![Elbow and silhouette](results/elbow_silhouette.png)

| k | 1 | 2 | 3 | **4** | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|----|
| Inertia | 39698 | 18638 | 4179 | **1160** | 1046 | 939 | 754 | 615 |
| Silhouette | – | 0.591 | 0.757 | **0.788** | 0.690 | 0.561 | 0.335 | 0.354 |

**Inertia alone is not a good way to pick k.** It *always* decreases as k grows (in the limit, one cluster per point gives inertia 0), so the "elbow" has to be judged by eye and can be ambiguous. Here the elbow is visible at k = 4, but inertia still falls from 1160 to 615 between k = 4 and k = 10, even though those extra clusters just split real blobs apart. The **silhouette score** penalises that: it peaks at k = 4 and drops afterwards, which confirms the choice. In practice, use both (and domain knowledge).

## Project structure

```
01-kmeans-from-scratch/
├── kmeans_scratch/
│   ├── kmeans.py          # the algorithm (NumPy only)
│   ├── data.py            # make_blobs wrapper
│   ├── evaluation.py      # inertia, silhouette, ARI, cluster matching
│   └── visualization.py   # the two plots
├── tests/test_kmeans.py   # 29 tests
├── run_experiment.py      # end-to-end experiment
├── results/               # generated plots and metrics.json
├── requirements.txt
└── pytest.ini
```

## Tests

`python -m pytest` runs 29 tests covering:

- **Hand-computed examples** – a 4-point dataset with a known exact solution; k = 1 equals the global mean.
- **Mathematical properties** – inertia never increases between iterations; every point is assigned to its nearest centroid; centroids are the means of their points at convergence; inertia decreases as k grows; same seed ⇒ same result.
- **Agreement with scikit-learn** – same inertia, same partition, same centroids on well-separated data; within 1 % inertia on overlapping data.
- **Edge cases and validation** – invalid `k`/`init`, NaN input, 1-D input, `predict` before `fit`, identical points, empty clusters.

## Limitations (known, by design)

- K-Means assumes **roughly spherical, similarly sized clusters** and uses Euclidean distance; it struggles with elongated or non-convex shapes (try DBSCAN or Gaussian Mixtures).
- You must choose **k** in advance.
- Results depend on initialisation (mitigated by k-means++ and `n_init`).
- The implementation favours **readability** over speed; scikit-learn's version is far faster on large data.
- Only the K-Means algorithm itself is written from scratch. Silhouette and ARI are taken from `sklearn.metrics`.

## Ideas to extend

- Mini-batch K-Means · K-Medoids · Gaussian Mixture Models (EM)
- Animate the iterations (GIF of centroids moving)
- Image colour quantisation with K-Means
- Benchmark runtime vs. number of points

## License

MIT – see the repository root [`LICENSE`](../LICENSE).
