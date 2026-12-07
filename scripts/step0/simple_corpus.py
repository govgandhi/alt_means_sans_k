"""Walk corpora on simple random graphs: k-regular (every degree equal) or Erdos-Renyi.

For seed s, draw G (GRAPHS below), keep its largest component relabelled 0..n-1, and run
WALKS_PER_NODE uniform random walks of LENGTH tokens from every node (same shape as the other
walk corpora). N = 3000 (owner's choice, 2026-12-02); mean degree 10 matches the BA panel (our
choice, not from a source).
Output: data/derived/step0/{graph}_walks_s{s}.npz (walks, strength = degree, ids), seeds 0-4.
Run: python scripts/step0/simple_corpus.py regular|er --out data/derived/step0
"""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np

N, MEAN_DEGREE = 3000, 10
WALKS_PER_NODE, LENGTH, SEEDS = 10, 80, range(5)
GRAPHS = {
    "regular": lambda s: nx.random_regular_graph(MEAN_DEGREE, N, seed=s),
    "er": lambda s: nx.gnp_random_graph(N, MEAN_DEGREE / (N - 1), seed=s),
}
WALK_SEED = {"regular": 6000, "er": 7000}

p = argparse.ArgumentParser()
p.add_argument("graph", choices=list(GRAPHS))
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
for s in SEEDS:
    g = GRAPHS[a.graph](s)
    g = nx.convert_node_labels_to_integers(g.subgraph(max(nx.connected_components(g), key=len)))
    n = g.number_of_nodes()
    A = nx.to_scipy_sparse_array(g, nodelist=range(n), format="csr")
    indptr, indices = A.indptr.astype(np.int64), A.indices
    degree = np.diff(indptr)
    rng = np.random.default_rng(WALK_SEED[a.graph] + s)
    walks = np.empty((WALKS_PER_NODE * n, LENGTH), dtype=np.int32)
    walks[:, 0] = np.repeat(np.arange(n), WALKS_PER_NODE)
    for t in range(1, LENGTH):
        cur = walks[:, t - 1]
        walks[:, t] = indices[indptr[cur] + (rng.random(len(cur)) * degree[cur]).astype(np.int64)]
    np.savez_compressed(a.out / f"{a.graph}_walks_s{s}.npz", walks=walks, strength=degree.astype(float), ids=np.arange(n))
    counts = np.bincount(walks.ravel(), minlength=n)
    print(f"{a.graph} seed {s}: {n} nodes in largest component, degrees {degree.min()}-{degree.max()}, "
          f"token counts {counts.min()}-{counts.max()}", flush=True)
