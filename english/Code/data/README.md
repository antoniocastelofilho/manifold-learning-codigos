# Data

`digits.npz` holds 1797 handwritten digits, each with 8 × 8 pixels: the matrix `X` has one image per row, with integer tones from 0 to 16, and the vector `y` tells which digit it is.

- **Authors:** E. Alpaydin and C. Kaynak.
- **Source:** *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, 1998, https://doi.org/10.24432/C50P49.
- **License:** [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **What changed:** it is the test part of the data set, the file `optdigits.tes`, with the same values, stored in NumPy format.

The MIT license of the codes does not apply to the digits. Whoever redistributes them must keep the attribution above.

The files `maps_*.npz` were computed by us, with the program `Code/figures/figures_ch5.py`. They hold the two-dimensional maps of the Swiss roll, the torus, the rotating images and the digits, so that the figures of Chapter 5 can be remade without scikit-learn and umap-learn.

The file `window.json` was also computed by us, with the part `window` of the program `Code/figures/figures_ch8.py`. It holds the errors and the counts of the reconstructions of Figure 8.3 and Table 8.5. The case of noise 0.08 with *h* = 0.1 is missing on purpose.
