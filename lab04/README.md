# Lab 04 – k-Means Clustering

Solutions for the k-means exercise sheet of the course *Analytics and Knowledge Discovery* (FH Salzburg).

The lab follows the analysis recipe from the lecture: EDA → is k-means suitable (ball-like clusters)? → choose k (visually and with the
elbow method) → interpret the clusters (centers, sizes). It goes from a small hand calculation to synthetic data where k-means works
(balls) or fails (moons, circles), and finally to real, sparse movie ratings.
Each exercise has its own Jupyter notebook. The code is kept simple, and every step is explained in Markdown.

## Contents

| Notebook | Data | Main result |
|---|---|---|
| [`KM1_conceptual.ipynb`](solutions/KM1_conceptual.ipynb) | 8 grid points | Loss: Clustering 1 = 40, Clustering 2 = 21.33, Clustering 3 = 9.33. The question is unfair, because the loss always falls with k (k = 8 gives 0); only 1 vs. 2 (both k = 2) can be compared. Voronoi: c₁ ← {1,2,5}, c₂ ← {3,4}, c₃ ← {6,7,8}. |
| [`KM2_balls_kmeans.ipynb`](solutions/KM2_balls_kmeans.ipynb) | `make_blobs`, 600 points, 4 balls | k-means fits. Visual choice and elbow both give k = 4; 4 clusters of 150 points, identical to the true groups. |
| [`KM3_moons_circles_kmeans.ipynb`](solutions/KM3_moons_circles_kmeans.ipynb) | `make_moons`, `make_circles` | k-means does not fit: no elbow, k = 2 cuts with a straight line (moons ARI 0.25, circles ARI 0). Clustering the radius separates the circles perfectly. |
| [`KM4_movies_kmeans.ipynb`](solutions/KM4_movies_kmeans.ipynb) | MovieLens, 610 users × 9 724 movies | No elbow. On the raw matrix k = 5 gives 1 huge cluster + single heavy raters. With popular movies and normalized users: 5 balanced taste groups, shown with word clouds. PCA with 250 PCs gives a similar result. k-means is not really suited to sparse ordinal ratings. |

## Project structure

```
lab04/
├── AKD_UEB04 kmeans.pdf       # exercise sheet
├── ml-latest-small/           # KM4: MovieLens (ratings.csv, movies.csv, ...)
└── solutions/
    └── KM1 … KM4 notebooks
```

## How to run

Requirements: Python 3.10 or newer.

```bash
pip install numpy pandas matplotlib scikit-learn wordcloud jupyter
jupyter notebook
```

Open the notebooks in the `solutions/` folder. KM4 loads the data with relative paths (`../ml-latest-small/`), so keep the folder layout as it is.

## Key points

- **The loss only compares clusterings with the same k.** It always decreases with k, so k is chosen at the *elbow* of the loss curve.
- **k-means assumes compact, ball-shaped, well-separated clusters** (it assigns each point to the nearest center, so the borders are straight lines).
- **No elbow = warning sign.** Moons, circles and movies all have smooth loss curves; k-means still returns clusters, but they are not meaningful.
- **Transformations can help:** the radius turns the circles into two compact groups.
- **Distance matters:** on sparse ratings with missing = 0 the Euclidean distance measures user activity, not taste. Normalizing user vectors (cosine similarity) gives interpretable clusters. PCA does not fix a bad distance.
