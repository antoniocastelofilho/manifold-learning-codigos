import numpy as np
from collections import deque


def align(N, neighbors):
    """Orthogonal matrices O[i] that align the bases
    N[i], from a support to its neighbors, breadth first."""
    O, queue = [None] * len(N), deque()
    for root in range(len(N)):
        if O[root] is None:
            O[root] = np.eye(N[root].shape[1])
            queue.append(root)
        while queue:
            i = queue.popleft()
            for j in neighbors[i]:
                if O[j] is None:
                    S = sum(N[j].T @ N[l] @ O[l]
                            for l in neighbors[j]
                            if O[l] is not None)
                    U, _, Vt = np.linalg.svd(S)
                    O[j] = U @ Vt
                    queue.append(j)
    return O
