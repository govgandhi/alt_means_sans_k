"""Pilot for PLAN 5.3 (link prediction, graph screening): Gensim-default norms vs degree on benchmark graphs.

Inputs: data/external/dclp_benchmark/raw/net_NAME.txt (edge lists from Aiyappa et al.'s figshare
archive, network-data.zip, sha256 939b1bb4...). Graph: symmetrized, self-loops removed, largest
connected component, nodes relabelled 0..n-1.
Training: identical to scripts/sampled_target/blog.py stage_train (defaults, normal mode): Gensim
defaults (d 100, window 5 shrinking, exponent 0.75, sample 1e-3, 5 negatives, min_count 5, 5 epochs,
alpha 0.025 -> 1e-4, workers 1), 10 walks x 80 tokens per node, uniform starts, one reused corpus,
vocabulary from the corpus seeded [12345].
Outputs: results/linkpred_pilot/NAME/graph.npz (adjacency), normal_sS.npz (U, V, degree, balanced and
raw norms). Plot: scripts/linkpred_pilot/plot_pilot.py.
Run: python -I scripts/linkpred_pilot/gensim_pilot.py NAME [SEED]   (pinned Gensim 4.4.0 environment)
"""

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/external/dclp_benchmark/raw"
OUT = ROOT / "results/linkpred_pilot"
R, L, NEG = 10, 80, 5
DEFAULTS = dict(vector_size=100, window=5, shrink_windows=True, ns_exponent=0.75, sample=1e-3, min_count=5, epochs=5)


def load_graph(name: str) -> tuple[sp.csr_array, dict]:
    e = np.loadtxt(RAW / f"net_{name}.txt", dtype=np.int64, ndmin=2)[:, :2]
    ids, e = np.unique(e, return_inverse=True)
    e = e.reshape(-1, 2)
    n0 = len(ids)
    A = sp.csr_array((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n0, n0))
    A = sp.csr_array(((A + A.T) > 0).astype(np.float64))
    A.setdiag(0)
    A.eliminate_zeros()
    _, lab = connected_components(A, directed=False)
    keep = lab == np.bincount(lab).argmax()
    A = sp.csr_array(A[keep][:, keep])
    info = dict(nodes_in_file=n0, nodes=A.shape[0], edges=int(A.sum() // 2), dropped_outside_lcc=int(n0 - keep.sum()))
    return A, info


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


def main(name: str, seed: int) -> None:
    from gensim.models import Word2Vec

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    A, info = load_graph(name)
    sp.save_npz(out / "graph.npz", sp.csr_matrix(A))
    n = A.shape[0]
    keys = np.array([str(i) for i in range(n)], dtype=object)
    m = Word2Vec(sg=1, hs=0, negative=NEG, workers=1, seed=seed, alpha=0.025, min_alpha=0.0001, **DEFAULTS)
    m.build_vocab(keys[walks(A, np.random.default_rng([12345]))].tolist())
    corpus = keys[walks(A, np.random.default_rng([seed, 0]))].tolist()
    t0 = time.perf_counter()
    m.train(corpus, total_examples=n * R, epochs=DEFAULTS["epochs"])
    U, V = np.zeros((n, DEFAULTS["vector_size"])), np.zeros((n, DEFAULTS["vector_size"]))
    for key, i in m.wv.key_to_index.items():
        U[int(key)], V[int(key)] = m.wv.vectors[i], m.syn1neg[i]
    kept = np.zeros(n, bool)
    kept[[int(k) for k in m.wv.key_to_index]] = True
    np.savez(out / f"normal_s{seed}.npz", U=U, V=V, degree=np.asarray(A.sum(1)).ravel(), kept=kept,
             norm_balanced=balanced(U, V), norm_raw=np.linalg.norm(U, axis=1), train_s=time.perf_counter() - t0, **info)
    print(f"[{name} s{seed}] {info}, min_count dropped {int((~kept).sum())}, {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
