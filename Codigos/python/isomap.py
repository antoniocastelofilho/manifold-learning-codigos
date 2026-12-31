from scipy.sparse.csgraph import shortest_path
from grafo import grafo
from pca_nucleo import pca_nucleo


def isomap(D, K, d):
    """Coordenadas do Isomap, distâncias no grafo dos K
    vizinhos e autovalores. O grafo deve ser conexo."""
    G = shortest_path(grafo(D, K), directed=False)
    Z, mu = pca_nucleo(-G**2 / 2, d)
    return Z, G, mu
