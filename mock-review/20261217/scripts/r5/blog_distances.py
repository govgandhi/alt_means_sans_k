"""Fraction of BlogCatalog node pairs beyond graph distance W (pairs with J_ij = 0 at window W
without deletion), from BFS on a random sample of sources. Read-only on the data file."""
import sys
import numpy as np, scipy.io, scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path, connected_components
A = scipy.io.loadmat(sys.argv[1])["network"]
A = sp.csr_array((A + A.T) > 0).astype(float)
A.setdiag(0); A.eliminate_zeros()
n = A.shape[0]; deg = np.asarray(A.sum(1)).ravel()
print("n", n, "edges", int(A.sum() / 2), "mean degree", deg.mean().round(2), "components", connected_components(A)[0])
rng = np.random.default_rng(0)
src = rng.choice(n, 400, replace=False)
D = shortest_path(A, unweighted=True, indices=src)
d = D[np.isfinite(D)]
for w in (1, 2, 3, 4, 5):
    print(f"share of ordered pairs (i!=j) at distance > {w}: {np.mean(d[d > 0] > w):.4f}")
print("max distance in sample", d.max())
# degree-1 node expected token count, 10 walks x 80 tokens per node, uniform starts (approx 10 + 790 k/<k>)
print("approx tokens of a degree-1 node:", round(10 + 790 / deg.mean(), 1))
