from scipy.sparse.csgraph import shortest_path
from graph import graph
from kernel_pca import kernel_pca


def isomap(D, K, d):
    """Isomap coordinates, distances in the graph of the
    K neighbors, eigenvalues. The graph must be connected."""
    G = shortest_path(graph(D, K), directed=False)
    Z, mu = kernel_pca(-G**2 / 2, d)
    return Z, G, mu
