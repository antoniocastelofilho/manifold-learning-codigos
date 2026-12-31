from itertools import combinations
import numpy as np


def partes(E):
    """Os subconjuntos não vazios de E."""
    return [s for r in range(1, len(E) + 1)
            for s in combinations(E, r)]


def anda(v, s, sinal=1):
    return tuple(a + sinal * (i in s)
                 for i, a in enumerate(v))


def acima(S):
    """Simplexos com um vértice a mais que S."""
    n, C = len(S[0]), []
    for i in range(len(S) - 1):
        E = [j for j in range(n) if S[i][j] < S[i + 1][j]]
        C += [S[:i + 1] + (anda(S[i], s),) + S[i + 1:]
              for s in partes(E) if len(s) < len(E)]
    livres = [j for j in range(n) if S[0][j] == S[-1][j]]
    for s in partes(livres):
        C.append((anda(S[0], s, -1),) + S)
        C.append(S + (anda(S[-1], s),))
    return C


def zero(F, S):
    """Zero da interpolante de F em S, ou None."""
    A = np.stack([np.r_[1, F(v)] for v in S], axis=1)
    if np.linalg.matrix_rank(A) < len(S):
        return None
    lam = np.linalg.solve(A, np.eye(len(S))[0])
    return lam @ np.array(S) if lam.min() >= 0 else None


def continua(F, S):
    """Vértices e arestas dos zeros da interpolante, a
    partir de um simplexo S que contém um zero."""
    V, A, fila = {S: zero(F, S)}, {}, [S]
    while fila:
        for C in acima(fila.pop()):
            if C not in A:
                A[C] = []
                for i in range(len(C)):
                    T = C[:i] + C[i + 1:]
                    if T not in V:
                        V[T] = zero(F, T)
                        if V[T] is not None:
                            fila.append(T)
                    if V[T] is not None:
                        A[C].append(T)
    return {T: p for T, p in V.items() if p is not None}, A
