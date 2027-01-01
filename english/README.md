# Manifold Learning: codes of the book

Python codes of the English version of the book *Manifold Learning*, by Antonio Castelo Filho. The codes of all twelve chapters are here. The codes of the Portuguese edition are in the [main folder](../README.md) of this repository; both versions give the same numbers.

The book prints only the short codes, which help to explain the ideas. Here are all of them: those printed, those left out of the text, and the programs that generate the figures and the numbers in the tables.

## Getting started

You need Python 3 with NumPy, SciPy, Matplotlib and scikit-image. In a terminal, inside this folder:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
python examples/chapter_01.py
```

On Windows, the second line is `.venv\Scripts\activate`, and `python3` may be called `python` or `py`.

Each program in `examples/` uses the codes of one chapter and prints the results on the screen, in a few seconds. That of Chapter 12, which puts all the steps together, may take up to half a minute.

## What each folder contains

| Folder | Contents |
|---|---|
| `Code/python/` | the functions, each in a file with its name |
| `Code/data/` | the data used in the experiments, with their source and license |
| `Code/figures/` | the programs that generate the figures and the numbers in the tables |
| `examples/` | a short program for each chapter, to see the codes at work |
| `Figures/` | the figures of the book, in PDF |

## Where each code is

The number is that of the listing in the book. The codes without a number are only here.

### Chapter 1: What Do the Data Say?

| Code | File | What it does |
|---|---|---|
| 1.1 | [`distances`](Code/python/distances.py) | Distances between all the points of a sample |
| 1.2 | [`distance_summary`](Code/python/distance_summary.py) | Relative variation of the distances and typical distance to the nearest neighbor |
| 1.3 | [`shuffle`](Code/python/shuffle.py) | Shuffling of the variables, one by one |
| only here | [`rotating_images`](Code/python/rotating_images.py) | Rotating images of the letter L, without the noise |

### Chapter 2: A Space That Summarizes: Linear Reduction

| Code | File | What it does |
|---|---|---|
| 2.1 | [`pca`](Code/python/pca.py) | Principal component analysis |
| 2.2 | [`mds`](Code/python/mds.py) | Classical multidimensional scaling |
| only here | [`discriminant`](Code/python/discriminant.py) | Directions that best separate the classes |
| only here | [`swiss_roll`](Code/python/swiss_roll.py) | Sample of the Swiss roll, uniform with respect to area |

### Chapter 3: The Manifold Hypothesis

| Code | File | What it does |
|---|---|---|
| 3.1 | [`dimension_pca`](Code/python/dimension_pca.py) | Dimension by local PCA |
| 3.2 | [`dimension_distances`](Code/python/dimension_distances.py) | Dimension from the distances to the neighbors |

### Chapter 4: Spectral Methods

| Code | File | What it does |
|---|---|---|
| 4.1 | [`kernel_pca`](Code/python/kernel_pca.py) | Kernel PCA |
| 4.2 | [`isomap`](Code/python/isomap.py) | Isomap; uses [`graph`](Code/python/graph.py) and [`kernel_pca`](Code/python/kernel_pca.py) |
| 4.3 | [`laplacian`](Code/python/laplacian.py) | Eigenvectors of the Laplacian, with the density correction |
| only here | [`graph`](Code/python/graph.py) | Graph of the *K* neighbors |
| only here | [`lle`](Code/python/lle.py) | Matrix of the LLE method and its smallest eigenvectors |
| only here | [`ltsa`](Code/python/ltsa.py) | Matrix of the local tangent space alignment (LTSA) |
| only here | [`graph_pca`](Code/python/graph_pca.py) | PCA with a graph and topological PCA |

### Chapter 5: Visualization and Evaluation

| Code | File | What it does |
|---|---|---|
| 5.1 | [`affinities`](Code/python/affinities.py) | The probabilities of t-SNE |
| 5.2 | [`tsne`](Code/python/tsne.py) | t-SNE, by gradient descent |
| 5.3 | [`trustworthiness`](Code/python/trustworthiness.py) | Trustworthiness and continuity |

### Chapter 6: Reconstructing Curves and Surfaces

| Code | File | What it does |
|---|---|---|
| 6.1 | [`normals`](Code/python/normals.py) | Normals by local PCA, oriented along a tree |
| 6.2 | [`partition`](Code/python/partition.py) | Partition of unity with local polynomials |
| only here | [`adaptive`](Code/python/adaptive.py) | Tree of cubes and robustness tests; uses [`partition`](Code/python/partition.py) |
| only here | [`hermite`](Code/python/hermite.py) | Radial interpolation with Hermite data, in any dimension |
| only here | [`local_rbf`](Code/python/local_rbf.py) | Radial corrections of the local height; uses [`hermite`](Code/python/hermite.py) and [`partition`](Code/python/partition.py) |

### Chapter 7: Reconstruction in Any Codimension

| Code | File | What it does |
|---|---|---|
| 7.1 | [`local_k`](Code/python/local_k.py) | Local function with *k* components |
| 7.2 | [`align`](Code/python/align.py) | Alignment of the normal bases, breadth first |
| only here | [`codimension`](Code/python/codimension.py) | The complete reconstruction, with synchronized frames or without frames; uses [`local_k`](Code/python/local_k.py) and [`partition`](Code/python/partition.py) |

### Chapter 8: From the Equation to the Complex

| Code | File | What it does |
|---|---|---|
| 8.1 | [`continuation`](Code/python/continuation.py) | Continuation on the Kuhn triangulation |
| only here | [`mesh`](Code/python/mesh.py) | The same continuation in blocks, faster, with the cells of all dimensions, the trimming, the counts and the projection of the data |

The version here is didactic. A fast implementation of the continuation, in C++, is FCH, by L. M. Reia, at https://github.com/lucasmreia/fch.

### Chapter 9: Topology

| Code | File | What it does |
|---|---|---|
| 9.1 | [`homology`](Code/python/homology.py) | Homology modulo 2, Betti numbers and Rips complex |
| only here | [`topology`](Code/python/topology.py) | Choice of well-spread data, homology with real coefficients and persistent Laplacian |

### Chapter 10: Analysis on the Manifold

| Code | File | What it does |
|---|---|---|
| 10.1 | [`cotangents`](Code/python/cotangents.py) | The matrices of the energy and of the areas of a mesh |
| 10.2 | [`heat`](Code/python/heat.py) | Distances by the heat method; uses [`cotangents`](Code/python/cotangents.py) |
| only here | [`surface`](Code/python/surface.py) | Triangle mesh from the complex, values at the data and graph of the edges; uses [`mesh`](Code/python/mesh.py) |

### Chapter 11: High Dimension

| Code | File | What it does |
|---|---|---|
| 11.1 | [`batch`](Code/python/batch.py) | All the local functions in a single computation; uses [`local_k`](Code/python/local_k.py) and [`partition`](Code/python/partition.py) |
| 11.2 | [`correct`](Code/python/correct.py) | Correction of the vertices by Gauss-Newton |
| only here | [`parallel`](Code/python/parallel.py) | The reconstruction in blocks and in several processes, and the alignment by levels; uses [`batch`](Code/python/batch.py) and [`codimension`](Code/python/codimension.py) |
| only here | [`network`](Code/python/network.py) | Small neural network, with its training, with NumPy only |
| only here | [`cubes`](Code/python/cubes.py) | Cell counts and Betti numbers of a hypersurface, from the signs of *F*; uses the Numba library |

### Chapter 12: Applications

| Code | File | What it does |
|---|---|---|
| 12.1 | [`workflow`](Code/python/workflow.py) | From the table to the complex, with all the steps of the book; uses [`codimension`](Code/python/codimension.py), [`parallel`](Code/python/parallel.py) and [`mesh`](Code/python/mesh.py) |
| 12.2 | [`delays`](Code/python/delays.py) | Delay vectors of a time series |
| only here | [`orientable`](Code/python/orientable.py) | Tells whether a surface is orientable |

The listings in the book leave out the first lines of the file, with the `import` statements. The files here are complete.

## Using a code in your own program

The files in `Code/python/` only define functions, so they show nothing when run by themselves. To use one of them, open Python in that folder:

```python
import numpy as np
from distances import distances

X = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
print(distances(X))
```

To use them from another folder, add the path first, as the programs in `examples/` do:

```python
import sys
sys.path.insert(0, "path/to/Code/python")
```

## Remaking the figures and the tables

```
python Code/figures/figures_ch1.py
python Code/figures/figures_ch2.py
python Code/figures/figures_ch3.py
python Code/figures/figures_ch4.py
python Code/figures/figures_ch5.py figures
python Code/figures/figures_ch6.py
python Code/figures/figures_ch7.py
python Code/figures/figures_ch8.py plane order window_figure surfaces exercises
python Code/figures/figures_ch9.py cycles meshes pentagon orientation rips laplacian
python Code/figures/figures_ch10.py
python Code/figures/figures_ch11.py cost pca batches network free auto fch exercises
python Code/figures/figures_ch12.py
```

| Program | Figures of the book | Tables of the book |
|---|---|---|
| [`figures_ch1.py`](Code/figures/figures_ch1.py) | 1.1 to 1.6 | 1.1 and 1.3 |
| [`figures_ch2.py`](Code/figures/figures_ch2.py) | 2.1 to 2.6 | 2.1, 2.2 and 2.3 |
| [`figures_ch3.py`](Code/figures/figures_ch3.py) | 3.1 to 3.5 | 3.1 and 3.3 |
| [`figures_ch4.py`](Code/figures/figures_ch4.py) | 4.1 to 4.6 | 4.2 and 4.3 |
| [`figures_ch5.py`](Code/figures/figures_ch5.py) | 5.1 to 5.6 | 5.2 |
| [`figures_ch6.py`](Code/figures/figures_ch6.py) | 6.1 to 6.7 | 6.1 to 6.4 |
| [`figures_ch7.py`](Code/figures/figures_ch7.py) | 7.1 to 7.3 | 7.1 and 7.2 |
| [`figures_ch8.py`](Code/figures/figures_ch8.py) | 8.1 to 8.3 | 8.1, 8.3 and 8.5 |
| [`figures_ch9.py`](Code/figures/figures_ch9.py) | 9.1 to 9.4 | 9.1 |
| [`figures_ch10.py`](Code/figures/figures_ch10.py) | 10.1 and 10.2 | 10.1 to 10.5 |
| [`figures_ch11.py`](Code/figures/figures_ch11.py) | 11.1 to 11.4 | 11.1, 11.2, 11.3 and 11.5 |
| [`fch_timings.py`](Code/figures/fch_timings.py) |  | 11.4 |
| [`figures_ch12.py`](Code/figures/figures_ch12.py) | 12.1 to 12.7 | 12.2 to 12.4 |
| [`figure_guide.py`](Code/figures/figure_guide.py) | that of the reading guide |  |
| [`repetitions.py`](Code/figures/repetitions.py) |  | 4.4 and 8.4 |
| [`exercises.py`](Code/figures/exercises.py) |  | those of the solutions of the exercises |

The programs write the figures to `Figures/`, over those that are there, and print on the screen the numbers of the tables, of the text and of some exercises.

The program of Chapter 4 takes one or two minutes. To run only one part, write its name: `roll`, `scale`, `rings`, `density`, `digits` or `images`. For example, `python Code/figures/figures_ch4.py rings`.

The program of Chapter 5 also has parts. The maps of Figure 5.6 are already computed, in `Code/data/maps_*.npz`, and the part `figures` only draws them. The parts `theory` and `leakage` need nothing else either. The others (`roll`, `torus`, `images`, `digits`, `noise`, `clusters` and `exercises`) use the libraries scikit-learn and umap-learn. Install them preferably in another environment, because umap-learn may require an older version of NumPy:

```
pip install -r ../requirements-mapas.txt
```

The first four recompute the maps and write over those that are there. Other versions of the libraries, or another computer, may slightly change the numbers of t-SNE and UMAP.

The program of Chapter 6 has the parts `weights`, `orientation`, `order`, `robustness`, `tree`, `hermite`, `torus`, `surface` and `exercises`. The part `torus` takes about two minutes, and the others, less than half a minute each.

The program of Chapter 7 has the parts `curve`, `torus4`, `torus6`, `comparison`, `mobius`, `pentagon` and `exercises`, and takes about two minutes.

In Chapter 8, the line above leaves out the part `window`, which makes the reconstructions of Table 8.5 and Figure 8.3 and takes longer. With each noise level up to 0.04, it takes about one to two minutes. With 0.08, the last case, *h* = 0.1, is much slower, and we interrupted it. Its results are already in `Code/data/window.json`, and the part `window_figure` uses them. To redo the computation for a single noise level, write it after the name of the part: `python Code/figures/figures_ch8.py window 0.02`.

In Chapter 9, the line above leaves out the parts `diagrams` and `exercises`, which use the package ripser:

```
pip install -r ../requirements-topologia.txt
```

The program of Chapter 10 has the parts `angles`, `mean`, `order`, `spectrum`, `unroll`, `regression`, `drawings` and `exercises`. Almost all of them take half a minute or less. The part `order` is the slowest, because of the finest mesh, of side 0.05. To use only one of the meshes, write the side after the name of the part: `python Code/figures/figures_ch10.py order 0.1`.

In Chapter 11, the line above leaves out the part `s2s2`, of the manifold of dimension 4 in **R**³² and Figure 11.4, which uses the Numba library. It may require an older version of NumPy, so it is better to install it in another environment:

```
pip install -r ../requirements-cubos.txt
python Code/figures/figures_ch11.py s2s2
```

The part `network` takes about three minutes, and the others, about one minute or less each. The times that the program prints depend on the computer. The parts `batches`, `network`, `free` and `s2s2` divide the work among four processes in a way that Windows does not offer. There, use WSL (Linux inside Windows).

The program `fch_timings.py` is here as a record of how the times of Table 11.4 were measured. It needs a Python interface to FCH that is neither part of this repository nor of the public FCH repository.

The program of Chapter 12 has the parts `images`, `burgers`, `series`, `limits`, `pentagon`, `synthetic`, `exercises`, `credit` and `steps`. The part `pentagon` takes about three to five minutes and stores the complex in `/tmp/pentagon_ch12.npz`, so as not to redo it the next time. On Windows, this path must be changed in the program. The others take less than half a minute each, except `credit`, which takes about two.

The line above leaves out two parts, which use data that are not here. Both data sets are from the UCI repository:

- The part `credit`, of Figure 12.6, uses [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), by I.-C. Yeh. Download the file and unzip it.
- The part `steps`, of Figure 12.5 and Table 12.4, uses [Daily and Sports Activities](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities), by B. Barshan and K. Altun. Download the file, of about 170 MB, and do not unzip it.

Write the path of the file after the name of the part, in quotation marks if it has spaces:

```
pip install -r ../requirements-credito.txt
python Code/figures/figures_ch12.py credit "default of credit card clients.xls"
python Code/figures/figures_ch12.py steps "daily+and+sports+activities.zip"
```

The program `repetitions.py` repeats, with ten random samples, experiments of Chapters 4, 7 and 8. It has the parts `window`, `halves`, `images` and `tori`, uses four processes and takes about twenty minutes, almost all of them in the part `window`. To run only one part, write its name, as in `python Code/figures/repetitions.py halves`.

The program `exercises.py` does the computations of the computer exercises solved in the book. Write the number of the exercise, as in `python Code/figures/exercises.py 8.13`. Each one takes less than a minute and a half. Exercise 5.16 uses the libraries of `requirements-mapas.txt`, and 11.14, that of `requirements-cubos.txt`.

The shuffled data and the random points depend on the random numbers. So, in the rows of the shuffled data, `examples/chapter_01.py` may differ from Table 1.3 in the last digit.

Tested with Python 3.13.18, NumPy 2.6.0, SciPy 1.18.1, Matplotlib 3.11.2, scikit-image 0.26.0, ripser 0.7.1 and xlrd 2.0.2. The maps of Chapter 5, with scikit-learn 1.10.0, umap-learn 0.6.1 and NumPy 2.5.5. The part `s2s2` of Chapter 11, with Numba 0.68.1 and NumPy 2.5.5.

## Related work

- Continuation by cubes, FCH (Chapters 8 and 11): L. M. Reia, M. Gameiro, T. B. M. Ribeiro and A. Castelo, *A Fast High-Dimensional Continuation Hypercubes Algorithm*, Computers & Graphics 129, 104237, 2025, https://doi.org/10.1016/j.cag.2025.104237.
- Synthetic data of the part `synthetic` (Chapter 12): generator from the master's dissertation of M. L. Ribeiro Junior (ICMC, USP, in preparation, 2026), without the missing values.

## License

The codes are under the MIT license, in the file [LICENSE](../LICENSE): they may be used, modified and distributed, provided that the copyright notice is kept. The license does not extend to the text of the book, to the figures in `Figures/` or to the data.

The handwritten digits in `Code/data/digits.npz` are by E. Alpaydin and C. Kaynak (UCI Machine Learning Repository, https://doi.org/10.24432/C50P49) and are under the CC BY 4.0 license. The details are in [`Code/data`](Code/data/README.md).

Two parts of the program of Chapter 12 ask for data sets that are not distributed here, both from the UCI Machine Learning Repository, under the CC BY 4.0 license: *Default of Credit Card Clients*, by I.-C. Yeh (https://doi.org/10.24432/C55S3H), and *Daily and Sports Activities*, by B. Barshan and K. Altun (https://doi.org/10.24432/C5C59F).
