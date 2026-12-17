"""R3 check: decompose the gap between Gensim's loss counter (what Appendix A validates) and the
update-consistent objective the solver minimizes, at the Appendix A 'svd' vectors (BA N=500, stage0).
counter_table : exact table, negatives read at -x (check_loss_formula.py)
counter_linear: positives at 0.996x-0.030, negatives at -(0.996x+0.030)   (linearized counter)
solver_xtilde : both at x~ = 0.996x-0.030                                   (step1.py / blog.py objective)
Run: uv run --no-project --python 3.13 --with gensim==4.4.0,networkx,numpy,scipy python -I checks/counter_vs_update_loss.py MIRROR"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import objective_conventions as oc  # noqa: E402
import networkx as nx  # noqa: E402
from gensim.models import Word2Vec  # noqa: E402

G = nx.barabasi_albert_graph(oc.N, oc.M_BA, seed=0)
csr = nx.to_scipy_sparse_array(G, nodelist=range(oc.N), format="csr")
for setting in ("stage0", "defaults"):
    rng = np.random.default_rng(1)
    keys = np.array([str(i) for i in range(oc.N)], dtype=object)
    cfg = oc.SETTINGS[setting]
    m = Word2Vec(vector_size=oc.D, window=oc.WIN, sg=1, hs=0, negative=oc.NEG, workers=1, seed=0, **cfg)
    m.build_vocab(keys[oc.walks(csr.indptr.astype(np.int64), csr.indices.astype(np.int64), rng)].tolist())
    q, kappa = oc.gensim_tables(m, oc.N)
    J, Nn = oc.expected_counts(csr.astype(float), q, kappa, oc.R, oc.L, oc.WIN, oc.NEG, cfg["shrink_windows"])
    X = np.log(J) - np.log(Nn)
    u, s, vt = np.linalg.svd(np.where(np.isfinite(X), X, -20))
    x = (u[:, :oc.D] * np.sqrt(s[:oc.D])) @ (vt[:oc.D].T * np.sqrt(s[:oc.D])).T
    ct = float((J * oc.table_terms(x) + Nn * oc.table_terms(-x)).sum())
    cl = float((J * oc.sp(-(0.996 * x - 0.030)) + Nn * oc.sp(0.996 * x + 0.030)).sum())
    so = float((J * oc.sp(-(0.996 * x - 0.030)) + Nn * oc.sp(0.996 * x - 0.030)).sum())
    print(f"{setting}: counter_linear/counter_table-1 = {cl/ct-1:+.2e}; solver/counter_table-1 = {so/ct-1:+.3%}")
