# Lab 06 – t-distributed Stochastic Neighbor Embedding (tSNE)

Solutions for the tSNE exercise sheet of the course *Analytics and Knowledge Discovery* (FH Salzburg).

The lab builds tSNE up from its parts and then uses it. First three hand-programmed exercises (input similarities, the
binary search for the local scale, gradient descent), then scikit-learn's `TSNE` on the balls data, on MNIST and on the
MovieLens users. Each exercise has its own Jupyter notebook. Every notebook starts with a **"Background – what you need to
know first"** section, so no prior knowledge of tSNE is assumed. The code is kept simple, and every step is explained in
Markdown.

## tSNE in five sentences (start here)

1. tSNE draws high-dimensional data (e.g. images with 784 pixels) as a 2-D scatter plot, so that points that are **close in
   the original data are also close in the plot**.
2. For every pair of points it computes an **input similarity** $S_{ij}$: a Gaussian bell curve of their distance, with a width
   $\sigma_i$ chosen separately for every point (tSNE1).
3. The width is chosen so that every point has the same "effective number of neighbours", the **perplexity**. A binary
   search finds it (tSNE2).
4. In the plot, the similarities $s_{ij}$ are computed with a wider bell curve (a t-distribution). Gradient descent (tSNE3) moves the
   points until the $s_{ij}$ match the $S_{ij}$ as well as possible (minimum of the KL divergence).
5. The result depends on the perplexity, the number of iterations and the random start. Only the **neighbourhoods** mean
   something: cluster sizes and distances between clusters do not (tSNE4–6).

## Contents

| Notebook | Data | Main result |
|---|---|---|
| [`tSNE1_input_similarities.ipynb`](solutions/tSNE1_input_similarities.ipynb) | `dataForPerplexity.csv`, 100 points, a sparse and a dense group | Three steps of the lecture (Gaussian, normalize rows, symmetrize). Small σ (0.1): only the nearest neighbour counts. Medium σ (0.3–1): two clear blocks. Large σ (3–10): all similarities ≈ 1/99. One σ cannot fit both densities: at σ = 0.3 point 0 (sparse) has 1 effective neighbour, point 50 (dense) 17. |
| [`tSNE2_entropy_binary_search.ipynb`](solutions/tSNE2_entropy_binary_search.ipynb) | same data | Entropy $H$ and perplexity $2^H$ (tested on simple cases). Perplexity grows monotonically with σ (max n − 1 = 99). Binary search: point 0, perplexity 10 → σ₀ = 0.762 (28 steps). It matches sklearn's internal search (difference 3·10⁻⁶). Dense points get small σᵢ, sparse points large ones. |
| [`tSNE3_gradient_descent.ipynb`](solutions/tSNE3_gradient_descent.ipynb) | loss = x⁵ − 5x⁴ + 5x³ + 5x² − 6x = x(x+1)(x−1)(x−2)(x−3) | Minima at x = 0.4561 and x = 2.6444. With α = 0.01: x₀ ∈ (−0.644, 1.544) ∪ (3.914, 4.410) → minimum 1, x₀ ∈ (1.544, 3.914) → minimum 2, x₀ < −0.644 or > 4.410 → diverges. The upper borders depend on the step size. |
| [`tSNE4_balls.ipynb`](solutions/tSNE4_balls.ipynb) | `make_blobs`, 600 points, 4 balls (+ bonus `dataFace.csv`) | 2-D and even 1-D tSNE separate the 4 balls perfectly, but the distances between the balls are not kept. Perplexity too low (2, 5): the balls break into many fake mini-clusters. Too high (300, 500): local detail is lost and the global layout of the original comes back. Face: eyes and mouth get equal size, and the shapes change with the perplexity. |
| [`tSNE5_mnist.ipynb`](solutions/tSNE5_mnist.ipynb) | MNIST, 3 000 images, PCA → 50 | (a) 50–200 iterations: still in the early exaggeration phase, digits squeezed into "arms" (purity 0.56–0.66). From 400 on: 10 groups, purity 0.87. 1000 is enough (the loss changes only −1.7 % from 1000 to 2000), but one run alone cannot show convergence. (b) Perplexities 5–100 all work (purity 0.86–0.87 vs 0.36 for PCA); 5 is frayed, 100 splits the 5s; perplexity 30 chosen. (c) 4 random starts: positions and orientation differ, but 87–92 % of the neighbours and the neighbouring groups (4–9, 3–8–5) are the same. The differences come from the random start and local minima. |
| [`tSNE6_movies.ipynb`](solutions/tSNE6_movies.ipynb) | MovieLens, 603 users × 450 popular movies, PCA → 50 | Every perplexity gives one round cloud, no separated groups. Only stable pattern: very active users sit together. Perplexity 30 chosen. k-means silhouette ≈ 0.37 for every k in the tSNE plot and ≈ 0.005 in the original space. k = 3: light entertainment (251), active "cinephiles" (209), 90s action/thriller mainstream (143). The centres cannot be mapped back (tSNE has no inverse), so the clusters are described by their members' mean original vectors. |

## Project structure

```
lab06/
├── AKD_VO02 data preparation.pdf   # exercise sheet (tSNE, despite the file name)
├── dataForPerplexity.csv           # tSNE1, tSNE2: 100 points, tab separated
├── dataFace.csv                    # bonus in tSNE4: 300 points, ";" separated
├── ml-latest-small/                # tSNE6: MovieLens (ratings.csv, movies.csv, ...)
├── data/sklearn_cache/             # tSNE5: MNIST download cache (not in git, downloaded automatically)
└── solutions/
    └── tSNE1 … tSNE6 notebooks
```

## How to run

Requirements: Python 3.10 or newer.

```bash
pip install numpy pandas matplotlib scipy scikit-learn jupyter
jupyter notebook
```

Open the notebooks in the `solutions/` folder. They load the data with relative paths (`../`), so keep the folder layout as
it is. tSNE5 downloads MNIST (~50 MB) on the first run and needs several minutes (about 20 tSNE runs). The other notebooks
take less than a minute each.

## Glossary

| Term | Meaning |
|---|---|
| similarity $S_{ij}$ | number between 0 and 1: how close point j is to point i (Gaussian of the distance) |
| local scale $\sigma_i$ | width of the Gaussian around point i: small in dense regions, large in sparse regions |
| entropy $H$ | how spread out a probability distribution is, in bits (0 = everything on one neighbour) |
| perplexity $P = 2^H$ | effective number of neighbours of a point; the main setting of tSNE (typically 5–50) |
| binary search | find a value by halving an interval again and again ("higher / lower" game) |
| gradient descent | minimize a function by stepping against the slope: $x_{t+1} = x_t - \alpha f'(x_t)$ |
| step size α | how far each gradient step goes; too small = slow, too large = overshoots or diverges |
| KL divergence | how badly the output similarities $s$ approximate the input similarities $S$; the loss tSNE minimizes |
| early exaggeration | first 250 iterations in sklearn, where all $S_{ij}$ are multiplied by 12 so that the clusters can form |

## Key points

- **tSNE keeps neighbourhoods, not distances.** Groups that are far apart or close together in the data can end up at any
  distance in the plot. Cluster sizes also mean nothing, because the local σᵢ removes density differences.
- **The perplexity is the most important setting.** Too low creates fake mini-clusters out of noise. Too high loses local
  structure (and with small clusters merges them). Try several values and trust only structure that stays.
- **The KL divergence cannot be used to choose the perplexity.** It is measured against different input similarities
  for every perplexity.
- **Gradient descent finds local minima, depending on the start and the step size** (tSNE3). That is why tSNE gives a
  different picture for every random start. Check the number of iterations, and run it several times.
- **tSNE has no inverse and no formula for new points.** Clusters found in a tSNE plot must be described and checked with
  the original data.
