import numpy as np


def reduz(D):
    """Redução módulo 2. D[j] é o conjunto de faces da
    célula j. Devolve os pares {criadora: destruidora}
    e as criadoras sem par."""
    dona, soltas = {}, set()
    for j, c in enumerate(D):
        c = set(c)
        while c and max(c) in dona:
            c ^= dona[max(c)][1]
        if c:
            dona[max(c)] = j, c
            soltas.discard(max(c))
        else:
            soltas.add(j)
    return {i: j for i, (j, _) in dona.items()}, soltas


def betti(faces, dim):
    """Números de Betti módulo 2 de um complexo."""
    soltas = list(reduz(faces)[1])
    return np.bincount(np.array(dim)[soltas],
                       minlength=max(dim) + 1)


def rips(D, r):
    """Células até a dimensão 2 do complexo de Rips
    das distâncias D, em ordem, com as escalas."""
    q = len(D)
    viz = [{j for j in range(i + 1, q) if D[i, j] <= r}
           for i in range(q)]
    S = [(0, (i,)) for i in range(q)]
    for i in range(q):
        for j in viz[i]:
            S.append((D[i, j], (i, j)))
            for k in viz[i] & viz[j]:
                e = max(D[i, j], D[i, k], D[j, k])
                S.append((e, (i, j, k)))
    S.sort(key=lambda s: (s[0], len(s[1]), s[1]))
    n = {s: a for a, (_, s) in enumerate(S)}
    F = [[n[s[:i] + s[i + 1:]] for i in range(len(s))]
         if len(s) > 1 else [] for _, s in S]
    return F, [e for e, _ in S], [len(s) - 1 for _, s in S]
