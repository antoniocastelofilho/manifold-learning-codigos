import numpy as np


def reduce(D):
    """Reduction modulo 2. D[j] is the set of faces of
    cell j. Returns the pairs {creator: destroyer}
    and the unpaired creators."""
    owner, unpaired = {}, set()
    for j, c in enumerate(D):
        c = set(c)
        while c and max(c) in owner:
            c ^= owner[max(c)][1]
        if c:
            owner[max(c)] = j, c
            unpaired.discard(max(c))
        else:
            unpaired.add(j)
    return {i: j for i, (j, _) in owner.items()}, unpaired


def betti(faces, dim):
    """Betti numbers modulo 2 of a complex."""
    unpaired = list(reduce(faces)[1])
    return np.bincount(np.array(dim)[unpaired],
                       minlength=max(dim) + 1)


def rips(D, r):
    """Cells up to dimension 2 of the Rips complex of
    the distances D, in order, with their scales."""
    q = len(D)
    nbr = [{j for j in range(i + 1, q) if D[i, j] <= r}
           for i in range(q)]
    S = [(0, (i,)) for i in range(q)]
    for i in range(q):
        for j in nbr[i]:
            S.append((D[i, j], (i, j)))
            for k in nbr[i] & nbr[j]:
                e = max(D[i, j], D[i, k], D[j, k])
                S.append((e, (i, j, k)))
    S.sort(key=lambda s: (s[0], len(s[1]), s[1]))
    n = {s: a for a, (_, s) in enumerate(S)}
    F = [[n[s[:i] + s[i + 1:]] for i in range(len(s))]
         if len(s) > 1 else [] for _, s in S]
    return F, [e for e, _ in S], [len(s) - 1 for _, s in S]
