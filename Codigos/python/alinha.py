import numpy as np
from collections import deque


def alinha(N, vizinhos):
    """Matrizes O[i], ortogonais, que alinham as bases
    N[i], de um suporte aos vizinhos, em largura."""
    O, fila = [None] * len(N), deque()
    for raiz in range(len(N)):
        if O[raiz] is None:
            O[raiz] = np.eye(N[raiz].shape[1])
            fila.append(raiz)
        while fila:
            i = fila.popleft()
            for j in vizinhos[i]:
                if O[j] is None:
                    S = sum(N[j].T @ N[l] @ O[l]
                            for l in vizinhos[j]
                            if O[l] is not None)
                    U, _, Vt = np.linalg.svd(S)
                    O[j] = U @ Vt
                    fila.append(j)
    return O
