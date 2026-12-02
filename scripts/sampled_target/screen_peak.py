"""Screen: which graphs give a norm peak (rise then fall) in a normal Gensim run?

One normal run per graph (one corpus, reused for 5 epochs), Fig. 1's default setting (column A of
scripts/step0/train.py: d = 100, window 5 shrinking, 5 negatives, ns_exponent 0.75, sample 1e-3,
min_count 5, 5 epochs), 10 walks per node of length 80 started at every node. Largest connected
component of each graph. Per-node raw norms (what Fig. 1(a)-(c) plot) and balanced norms are saved.
Graphs (choices for the screen, not taken from a source):
  ba_m5      networkx BA, N = 10^4, m = 5, seed 0 (the step-1 graph)
  ba_m2      networkx BA, N = 10^4, m = 2, seed 0
  chunglu    Chung-Lu, N = 10^4, expected degrees ~ power law exponent 2.2, mean 10, max 500, seed 0
  lfr        networkx LFR, N = 10^4, tau1 2.5, tau2 1.5, mu 0.2, mean degree 10, max 300, seed 0
  blog       BlogCatalog (data/external/blogcatalog/downloads/blogcatalog.mat, fetch_data.py)
Stages: train GRAPH -> results/sampled_target/screen/GRAPH.npz;  plot -> screen.png
Run: .venv/bin/python -I scripts/sampled_target/screen_peak.py train GRAPH
     .venv/bin/python -I scripts/sampled_target/screen_peak.py plot
"""

import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sampled_target/screen"
R, L = 10, 80
DEFAULTS = dict(vector_size=100, window=5, shrink_windows=True, negative=5, ns_exponent=0.75,
                sample=1e-3, epochs=5, min_count=5, sg=1, hs=0, workers=1, seed=0)
GRAPHS = ["ba_m5", "ba_m2", "chunglu", "lfr", "blog"]


def build(name: str) -> sp.csr_array:
    if name.startswith("ba_m"):
        G = nx.barabasi_albert_graph(10_000, int(name[-1]), seed=0)
    elif name == "chunglu":
        rng = np.random.default_rng(0)
        w = np.minimum((rng.pareto(1.2, 10_000) + 1), 500.0)
        w *= 10 / w.mean()
        G = nx.expected_degree_graph(w.tolist(), seed=0, selfloops=False)
    elif name == "lfr":
        G = nx.LFR_benchmark_graph(10_000, 2.5, 1.5, 0.2, average_degree=10, max_degree=300,
                                   min_community=50, seed=0)
        G.remove_edges_from(nx.selfloop_edges(G))
    else:
        import scipy.io

        A = sp.csr_array(scipy.io.loadmat(ROOT / "data/external/blogcatalog/downloads/blogcatalog.mat")["network"])
        G = nx.from_scipy_sparse_array(((A + A.T) > 0).astype(float))
        G.remove_edges_from(nx.selfloop_edges(G))
    A = nx.to_scipy_sparse_array(G, format="csr", dtype=float)
    _, lab = cg.connected_components(A)
    keep = np.flatnonzero(lab == np.bincount(lab).argmax())
    return sp.csr_array(A[keep][:, keep])


def walks(A: sp.csr_array, rng: np.random.Generator) -> np.ndarray:
    n = A.shape[0]
    indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    w = np.empty((n * R, L), dtype=np.int64)
    w[:, 0] = np.repeat(np.arange(n), R)
    for t in range(1, L):
        cur = w[:, t - 1]
        deg = indptr[cur + 1] - indptr[cur]
        w[:, t] = indices[indptr[cur] + (rng.random(len(cur)) * deg).astype(np.int64)]
    return w


def balanced(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def train(name: str) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_control_gensim import blas_check
    from gensim.models import Word2Vec

    err = max(abs(v / float(k) - 1) for k, v in blas_check(strict=False)["dot_products"].items() if float(k))
    assert err < 1e-6, f"Gensim BLAS dot product off by {err:.1e} relative"
    t0 = time.perf_counter()
    A = build(name)
    n = A.shape[0]
    keys = np.array([str(i) for i in range(n)], dtype=object)
    corpus = keys[walks(A, np.random.default_rng([0, 0]))].tolist()
    m = Word2Vec(corpus, alpha=0.025, min_alpha=0.0001, **DEFAULTS)
    idx = np.array([m.wv.key_to_index.get(str(i), -1) for i in range(n)])
    ok = idx >= 0
    U, V = m.wv.vectors[idx[ok]].astype(np.float64), m.syn1neg[idx[ok]].astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()[ok]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{name}.npz", degree=deg, raw=np.linalg.norm(U, axis=1), balanced=balanced(U, V),
             n_nodes=n, n_kept=int(ok.sum()))
    print(f"{name}: {n} nodes ({int(ok.sum())} kept), degree {deg.min():.0f}-{deg.max():.0f}, "
          f"BLAS err {err:.1e}, {time.perf_counter() - t0:.0f}s", flush=True)


def curve(deg: np.ndarray, y: np.ndarray):
    e = 10 ** np.arange(np.floor(np.log10(deg.min()) * 4) / 4, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, e)
    keep = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
    x = np.array([np.exp(np.log(deg[idx == b]).mean()) for b in keep])
    m = np.array([y[idx == b].mean() for b in keep])
    se = np.array([y[idx == b].std(ddof=1) / np.sqrt((idx == b).sum()) for b in keep])
    return x, m, se


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [g for g in GRAPHS if (OUT / f"{g}.npz").exists()]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        z = np.load(OUT / f"{name}.npz")
        deg, y = z["degree"], z["raw"] / z["raw"].mean()
        ax.hexbin(deg, y, xscale="log", gridsize=(40, 35), bins="log", cmap="Greys", mincnt=1)
        x, m, se = curve(deg, y)
        ax.errorbar(x, m, yerr=2 * se, fmt="o-", color="tab:red", ms=4, capsize=2, lw=1.5)
        k = int(np.argmax(m))
        rise = m[k] - m[0]
        peak = 0 < k < len(m) - 1 and rise > 2 * np.hypot(se[k], se[0]) and m[k] - m[-1] > 2 * np.hypot(se[k], se[-1])
        ax.set(xscale="log", xlabel="degree", ylabel="raw norm / run mean" if ax is axes[0][0] else None,
               title=f"{name}: {'PEAK' if peak else 'no peak'} at degree {x[k]:.0f}\nrise {rise:+.3f}, "
                     f"fall {m[k] - m[-1]:+.3f} (bars: 2 s.e.)")
    fig.suptitle("Normal Gensim run (one corpus, 5 epochs), Fig. 1 default setting")
    fig.tight_layout()
    fig.savefig(OUT / "screen.png", dpi=130)
    print("wrote", OUT / "screen.png")


if __name__ == "__main__":
    train(sys.argv[2]) if sys.argv[1] == "train" else plot()
