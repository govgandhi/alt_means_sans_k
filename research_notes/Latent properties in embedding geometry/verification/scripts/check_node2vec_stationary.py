"""Exact node2vec stationary node measure vs degree (checks the Avena et al. 2026 claim).

Builds a connected G(n, p) graph (seed fixed), lifts node2vec to directed edges with weights
1/p (return), 1 (to a common neighbour = triangle move), 1/q (forward), solves for the stationary
law on directed edges, and projects to nodes (pi(v) = sum over edges ending at v).
Reports max |pi(v) / (d_v / 2|E|) - 1| for several (p, q).
Run: python3 -I check_node2vec_stationary.py
"""
import numpy as np

rng = np.random.default_rng(3)
n = 40
while True:
    A = np.triu(rng.random((n, n)) < 0.15, 1)
    A = (A | A.T).astype(int)
    d = A.sum(1)
    if d.min() > 0:
        break
edges = [(u, v) for u in range(n) for v in range(n) if A[u, v]]
idx = {e: i for i, e in enumerate(edges)}
deg = A.sum(1)
tri = np.diag(np.linalg.matrix_power(A, 3)) // 2


def stationary_nodes(p: float, q: float) -> np.ndarray:
    P = np.zeros((len(edges), len(edges)))
    for (s, u), i in idx.items():
        nb = np.flatnonzero(A[u])
        w = np.array([1 / p if v == s else (1.0 if A[s, v] else 1 / q) for v in nb])
        for v, wv in zip(nb, w / w.sum()):
            P[i, idx[(u, v)]] = wv
    vals, vecs = np.linalg.eig(P.T)
    pe = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    pe /= pe.sum()
    return np.bincount([v for (_, v) in edges], weights=pe, minlength=n)


print(f"n={n}, |E|={deg.sum() // 2}, triangles per node range {tri.min()}..{tri.max()}")
for p, q in [(1, 1), (4, 1), (0.25, 1), (1, 4), (1, 0.25), (4, 0.25)]:
    pi = stationary_nodes(p, q)
    dev = np.abs(pi / (deg / deg.sum()) - 1).max()
    print(f"p={p:<5} q={q:<5} (alpha=1/p, beta=1, gamma=1/q): max |pi/(d/2E) - 1| = {dev:.2e}")
