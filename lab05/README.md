# Lab 05 – Hierarchical Clustering

Solutions for the hierarchical clustering exercise sheet of the course *Analytics and Knowledge Discovery* (FH Salzburg).

The lab follows the analysis recipe from the lecture: EDA → which linkage fits the shape of the data? → choose the number of clusters
from the dendrogram (and a plot) → compare linkages and interpret the clusters. It starts with two hand calculations (points on a grid,
a similarity graph), then uses synthetic data where different linkages work or fail (balls, moons), and ends with real movie ratings.
Each exercise has its own Jupyter notebook. The code is kept simple, and every step is explained in Markdown.

## Contents

| Notebook | Data | Main result |
|---|---|---|
| [`HC1_conceptual.ipynb`](solutions/HC1_conceptual.ipynb) | 9 grid points, Manhattan distance | Single: 6+7 (1), 8+9 (2), 1+3 (4), +2 (5), {6,7}+{8,9} (6), 4+5 (7), +{6..9} (7), all (13). Complete: 6+7, 8+9, 1+3, 4+5 (7), +2 (9), {6,7}+{8,9} (9), {4,5}+{6..9} (16), all (34). Both give {1,2,3} / {4..9} for 2 clusters. |
| [`HC2_graph.ipynb`](solutions/HC2_graph.ipynb) | 5-node similarity graph | Single linkage: {A,B} and {C,D,E}. Complete linkage: {A,B}, {C,D}, {E} for 3 clusters, then a three-way tie at similarity 0, so 2 clusters are not unique. k-means does not work directly: there are no feature vectors and no means, only after an embedding (spectral clustering) or with k-medoids. |
| [`HC3_balls.ipynb`](solutions/HC3_balls.ipynb) | `make_blobs`, 600 points, 4 balls | Ward dendrogram and plot both give 4 clusters. Every linkage is perfect (ARI = 1). With overlapping balls: average 0.97, Ward 0.93, complete 0.82, single 0.33 (chaining and outliers). |
| [`HC4_moons.ipynb`](solutions/HC4_moons.ipynb) | `make_moons`, 500 points | Only single linkage finds the moons (ARI = 1, one merge far above the rest in its dendrogram). Complete, average and Ward give 0.45–0.56. With more noise, single linkage gives 499 + 1, but cutting into 10 clusters and keeping the 2 big ones gets ARI = 1 again. |
| [`HC5_movies.ipynb`](solutions/HC5_movies.ipynb) | MovieLens, 603 users × 450 popular movies | Ward dendrogram gives k = 3: feel-good 90s mainstream (95), light entertainment / blockbusters (320) and cinephiles (188, very active users). Single and average linkage give one giant cluster plus outliers, and complete linkage is unstable. The silhouette is ≈ 0 for every linkage. "Best": Ward. |

## Project structure

```
lab05/
├── AKD_UEB05 hierarchical clustering.pdf   # exercise sheet
├── ml-latest-small/                        # HC5: MovieLens (ratings.csv, movies.csv, ...)
└── solutions/
    └── HC1 … HC5 notebooks
```

## How to run

Requirements: Python 3.10 or newer.

```bash
pip install numpy pandas matplotlib scipy scikit-learn jupyter
jupyter notebook
```

Open the notebooks in the `solutions/` folder. HC5 loads the data with relative paths (`../ml-latest-small/`), so keep the folder layout as it is.

## Key points

- **The linkage decides what a "cluster" is.** Single linkage (closest pair) follows chains and arbitrary shapes. Complete linkage (farthest pair), average linkage and Ward (smallest increase of the within-cluster SSE) prefer compact, ball-shaped groups.
- **Single linkage is sensitive to noise:** a few points between groups chain them together, and outliers stay as clusters of their own until the end.
- **Choose the number of clusters from the dendrogram:** cut where there is a big gap between merge heights. No gap (a "comb", or heights that shrink evenly) means no natural clusters.
- **Ties:** when several merges have the same distance, the result depends on the choice. With sparse similarities (many zeros), complete linkage soon cannot decide any more.
- **Hierarchical clustering only needs pairwise distances/similarities**, so it also works on graphs, where k-means needs vectors and means.
- **The silhouette favours round clusters.** It is lower for the perfect moons solution than for the wrong ones, and ≈ 0 for every linkage on the movie data.
