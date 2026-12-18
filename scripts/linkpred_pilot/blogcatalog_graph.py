"""BlogCatalog as a link-prediction pilot graph, in the layout split.py reads (owner, 2026-12-10: same 25% protocol as
the other graphs; replaces the 12-02 10% splits of blog_1202.py, archived).
Graph: blog.graph() (data/external/blogcatalog/downloads/blogcatalog.mat; symmetrized, no self-loops), the graph of
Fig. 2; it is one connected component, checked here, so the largest component is the whole graph.
Output: results/linkpred_pilot/BlogCatalog/graph.npz. Then: python -I scripts/linkpred_pilot/split.py BlogCatalog K.
Run: python -I scripts/linkpred_pilot/blogcatalog_graph.py
"""
import sys
from pathlib import Path

import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/sampled_target"))
import blog  # noqa: E402

A = sp.csr_matrix(blog.graph())
assert connected_components(A, directed=False)[0] == 1
out = ROOT / "results/linkpred_pilot/BlogCatalog"
out.mkdir(parents=True, exist_ok=True)
sp.save_npz(out / "graph.npz", A)
print(f"BlogCatalog: {A.shape[0]} nodes, {A.nnz // 2} edges -> {out / 'graph.npz'}")
