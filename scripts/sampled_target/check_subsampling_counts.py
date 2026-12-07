"""Pair-level check of the expected-count formula (target.expected_counts) against a direct
simulation of Gensim's skip-gram pair generation, with subsampling.

The simulator reimplements, token by token, the rules read from gensim 4.4.0
(word2vec.py prepare_vocab; word2vec_inner.pyx train_batch_sg, w2v_fast_sentence_sg_neg):
  - each token of node i is kept independently with probability kappa_i; deleted tokens are
    removed before windows are formed (kappa_i = 0 models min_count);
  - each kept position draws b uniform on {0..W-1} and uses window W - b (fixed window: b = 0);
  - every kept token within that window of the center is one pair, trained with the window token
    as input (syn0) and the center as predicted output (syn1neg);
  - each pair draws k negatives from q for the predicted slot; a draw equal to the true output is
    skipped.
Counts are indexed [input, output].

Graph: networkx BA(n=40, m=2, seed 0). Walks: L=15, R per node per batch, simple random walk.
kappa: Gensim's keep rule at sample t=0.03 on the expected counts, plus node 0 set to 0.
Two start laws (uniform per node, degree-proportional) x two windows (fixed, shrinking), W=3.
Pass rule (fixed before running): over all entries with expected count > 0,
  max |z| <= 5 and mean z^2 in [0.85, 1.15], z = (batch mean - formula) / s.e. over batches;
and every entry with expected count 0 is never observed. Same rule for J and N.
Output: results/sampled_target/subsampling_check.json
Run: .venv/bin/python -I scripts/sampled_target/check_subsampling_counts.py
"""

import json
import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from target import expected_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / os.environ.get("SUB_OUT", "results/sampled_target/subsampling_check.json")
N, M_BA, L, W, K, R, T = 40, 2, 15, 3, 2, 400, 0.03
BATCHES = int(os.environ.get("SUB_BATCHES", "60"))


def simulate(A, s0, kappa, q, shrink, rng):
    n = A.shape[0]
    indptr, indices = A.indptr, A.indices
    starts = rng.choice(n, size=R * n, p=s0)
    w = np.empty((len(starts), L), dtype=np.int64)
    w[:, 0] = starts
    for t in range(1, L):
        cur = w[:, t - 1]
        deg = indptr[cur + 1] - indptr[cur]
        w[:, t] = indices[indptr[cur] + (rng.random(len(cur)) * deg).astype(np.int64)]
    keep = rng.random(w.shape) < kappa[w]
    order = np.argsort(~keep, axis=1, kind="stable")  # kept tokens first, original order kept
    tok = np.take_along_axis(w, order, axis=1)
    length = keep.sum(1)
    valid = np.arange(L)[None, :] < length[:, None]
    b = rng.integers(0, W, size=w.shape) if shrink else np.zeros(w.shape, dtype=np.int64)
    Jc = np.zeros((n, n))
    inp, out = [], []
    for r in range(1, W + 1):
        both = valid[:, :-r] & valid[:, r:]
        left, right = tok[:, :-r], tok[:, r:]
        m1 = both & (r <= W - b[:, :-r])  # center = left, window token = right
        m2 = both & (r <= W - b[:, r:])   # center = right, window token = left
        inp += [right[m1], left[m2]]
        out += [left[m1], right[m2]]
    inp, out = np.concatenate(inp), np.concatenate(out)
    np.add.at(Jc, (inp, out), 1)
    neg = rng.choice(n, size=(len(inp), K), p=q)
    ok = neg != out[:, None]
    Nc = np.zeros((n, n))
    np.add.at(Nc, (np.repeat(inp, K)[ok.ravel()], neg.ravel()[ok.ravel()]), 1)
    return Jc, Nc


def compare(batches, expected):
    x = np.array(batches)
    mean, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
    pos = expected > 0
    z = (mean[pos] - expected[pos]) / np.maximum(se[pos], 1e-12)
    return dict(max_abs_z=float(np.abs(z).max()), mean_z2=float((z ** 2).mean()), entries=int(pos.sum()),
                observed_where_zero=float(mean[~pos].sum()),
                total_rel_diff=float(mean.sum() / expected.sum() - 1),
                passed=bool(np.abs(z).max() <= 5 and 0.85 <= (z ** 2).mean() <= 1.15 and mean[~pos].sum() == 0))


def main() -> None:
    A = sp.csr_array(nx.to_scipy_sparse_array(nx.barabasi_albert_graph(N, M_BA, seed=0), format="csr", dtype=float))
    deg = np.asarray(A.sum(1)).ravel()
    pi = deg / deg.sum()
    thr = T  # threshold as a share of the retained total (Gensim: sample * retain_total)
    kappa = np.minimum(1.0, (np.sqrt(pi / thr) + 1) * thr / pi)
    kappa[0] = 0.0
    q = np.where(kappa > 0, pi ** 0.75, 0.0)
    q /= q.sum()
    res = dict(n=N, L=L, W=W, k=K, walks_per_node_per_batch=R, batches=BATCHES,
               kappa_min=float(kappa[kappa > 0].min()), nodes_subsampled=int((kappa < 1).sum()), cases={})
    rng = np.random.default_rng(20261205)
    for start in ("uniform", "degree"):
        s0 = np.full(N, 1 / N) if start == "uniform" else pi
        for shrink in (False, True):
            J, Nn = expected_counts(A, q, kappa, R, L, W, K, shrink, s0=s0)
            sims = [simulate(A, s0, kappa, q, shrink, rng) for _ in range(BATCHES)]
            key = f"{start}_{'shrink' if shrink else 'fixed'}"
            res["cases"][key] = dict(J=compare([s[0] for s in sims], J), N=compare([s[1] for s in sims], Nn))
            print(key, res["cases"][key], flush=True)
    res["passed"] = all(c[x]["passed"] for c in res["cases"].values() for x in ("J", "N"))
    OUT.write_text(json.dumps(res, indent=1))
    print("passed:", res["passed"])


if __name__ == "__main__":
    main()
