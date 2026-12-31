from itertools import combinations
import numpy as np


def parts(E):
    """The nonempty subsets of E."""
    return [s for r in range(1, len(E) + 1)
            for s in combinations(E, r)]


def move(v, s, sign=1):
    return tuple(a + sign * (i in s)
                 for i, a in enumerate(v))


def above(S):
    """Simplices with one more vertex than S."""
    n, C = len(S[0]), []
    for i in range(len(S) - 1):
        E = [j for j in range(n) if S[i][j] < S[i + 1][j]]
        C += [S[:i + 1] + (move(S[i], s),) + S[i + 1:]
              for s in parts(E) if len(s) < len(E)]
    free = [j for j in range(n) if S[0][j] == S[-1][j]]
    for s in parts(free):
        C.append((move(S[0], s, -1),) + S)
        C.append(S + (move(S[-1], s),))
    return C


def zero(F, S):
    """Zero of the interpolant of F on S, or None."""
    A = np.stack([np.r_[1, F(v)] for v in S], axis=1)
    if np.linalg.matrix_rank(A) < len(S):
        return None
    lam = np.linalg.solve(A, np.eye(len(S))[0])
    return lam @ np.array(S) if lam.min() >= 0 else None


def continuation(F, S):
    """Vertices and edges of the zeros of the interpolant,
    starting from a simplex S that contains a zero."""
    V, A, queue = {S: zero(F, S)}, {}, [S]
    while queue:
        for C in above(queue.pop()):
            if C not in A:
                A[C] = []
                for i in range(len(C)):
                    T = C[:i] + C[i + 1:]
                    if T not in V:
                        V[T] = zero(F, T)
                        if V[T] is not None:
                            queue.append(T)
                    if V[T] is not None:
                        A[C].append(T)
    return {T: p for T, p in V.items() if p is not None}, A
