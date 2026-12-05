# AI Algorithm Lab

[![CI](https://github.com/monibmn/ai-algorithm-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/ai-algorithm-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A daily lab where classic AI / machine-learning algorithms are **implemented from scratch**,
**tested**, and **compared against a reference library**. The goal is to understand what happens
inside the algorithm instead of treating it as a black box.

## Standard for every project

Each project lives in its own folder and must contain:

- ✅ a **readable implementation** of the algorithm
- ✅ an **English README** with an explanation and run instructions
- ✅ **at least one image** of the output
- ✅ **simple tests** that verify the implementation is correct

## Projects

| Day | Project | Topic | Key ideas |
|----:|---------|-------|-----------|
| 01 | [K-Means from Scratch](01-kmeans-from-scratch/) | Unsupervised learning | Lloyd's algorithm, k-means++, Inertia, Silhouette, ARI, Elbow method |

_More projects are added regularly._

## Running a project

Every project is self-contained:

```bash
cd 01-kmeans-from-scratch
pip install -r requirements.txt
python run_experiment.py
python -m pytest
```

## License

MIT – see [LICENSE](LICENSE).
