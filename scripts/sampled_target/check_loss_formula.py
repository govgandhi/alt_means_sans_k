"""Stage 0 check (analysis/sampled_target_stage0_protocol.md): is our expected-loss formula
Gensim's average loss? No training: vectors are frozen, Gensim's own C code draws the
negatives and sums the loss (alpha = 0, compute_loss), averaged over fresh corpora.

Graph: networkx BA(N=500, m=5, seed 0). Stage 0 switches: fixed window 5, ns_exponent 1,
sample 0, k = 5, 10 walks per node of length 80 (uniform starts), min_count 1, d = 20.
Gensim details mirrored in the formula (gensim 4.4.0, word2vec_inner.pyx):
  - input vector = context token (syn0), output = center token (syn1neg);
  - a negative equal to the center is skipped;
  - pairs with |score| >= 6 add no loss; log sigmoid is read from Gensim's 1000-bin table,
    indexed as int((x + 6) * 83): the compiled C uses integer (1000 / 6) / 2 = 83, not 83.33
    (word2vec_inner.c), so Gensim reads sigmoid at about 0.996 x - 0.024, in training too;
  - negatives drawn by bisect_left on cum_table (exact slot probabilities used).
Gensim accumulates the loss in float32, so it is reset and read every 25 walks.
Vector sets: 'random' (scores ~ N(0,1)) and 'svd' (rank-20 balanced SVD of log(J/N)).
Pass (fixed before running): |formula - mean| <= 3 s.e. and <= 0.1% of the mean, both sets.
Output: results/sampled_target/stage0/loss_check.{json,npz} (npz: per-corpus Gensim losses)
Run: .venv/bin/python -I scripts/sampled_target/check_loss_formula.py [N_CORPORA]
"""

import json
import sys
import time
from pathlib import Path

import gensim
import networkx as nx
import numpy as np
from gensim.models import Word2Vec
from gensim.models.word2vec_inner import train_batch_sg

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sampled_target/stage0"
N, M_BA, R, L, WIN, NEG, D = 500, 5, 10, 80, 5, 5, 20
N_CORPORA = int(sys.argv[1]) if len(sys.argv) > 1 else 200
BATCH = 25
TABLE = np.log(1 / (1 + np.exp(-((np.arange(1000) / 1000 * 2 - 1) * 6).astype(np.float32))))


def walks(indptr, indices, rng):
    starts = np.repeat(np.arange(N), R)
    w = np.empty((len(starts), L), dtype=np.int64)
    w[:, 0] = starts
    for t in range(1, L):
        cur = w[:, t - 1]
        deg = indptr[cur + 1] - indptr[cur]
        w[:, t] = indices[indptr[cur] + (rng.random(len(cur)) * deg).astype(np.int64)]
    return w


def expected_counts(A, q):
    P = A / A.sum(1, keepdims=True)
    s = [np.full(N, 1 / N)]
    for _ in range(L - 1):
        s.append(s[-1] @ P)
    s = np.array(s)
    J, Pr = np.zeros((N, N)), np.eye(N)
    for r in range(1, WIN + 1):
        Pr = Pr @ P
        B = s[: L - r].sum(0)[:, None] * Pr
        J += B + B.T
    J *= R * N
    Nn = NEG * q[None, :] * (J.sum(1, keepdims=True) - J)
    return J, Nn


def gensim_loss_terms(x):
    inside = np.abs(x) < 6
    idx = np.clip(((x.astype(np.float32) + 6) * (1000 // 6 // 2)).astype(np.int64), 0, 999)
    return np.where(inside, -TABLE[idx], 0.0)


def main() -> None:
    timing = {}
    t0 = time.perf_counter()
    G = nx.barabasi_albert_graph(N, M_BA, seed=0)
    A = nx.to_numpy_array(G, nodelist=range(N))
    csr = nx.to_scipy_sparse_array(G, nodelist=range(N), format="csr")
    indptr, indices = csr.indptr.astype(np.int64), csr.indices.astype(np.int64)
    rng = np.random.default_rng(1)
    keys = np.array([str(i) for i in range(N)], dtype=object)

    model = Word2Vec(vector_size=D, window=WIN, shrink_windows=False, sg=1, hs=0, negative=NEG,
                     ns_exponent=1.0, sample=0, min_count=1, workers=1, seed=0, compute_loss=True)
    model.build_vocab(keys[walks(indptr, indices, rng)].tolist())
    order = np.array([int(k) for k in model.wv.index_to_key])  # gensim index -> node
    cum = model.cum_table.astype(np.int64)
    slots = np.diff(np.concatenate([[-1], cum[:-1], [cum[-1] - 1]]))
    q_g = slots / cum[-1]
    q = np.empty(N)
    q[order] = q_g
    timing["setup_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    J, Nn = expected_counts(A, q)
    X = np.log(J) - np.log(Nn)
    timing["formula_counts_s"] = time.perf_counter() - t0

    u, sv, vt = np.linalg.svd(np.where(np.isfinite(X), X, -20))
    sets = {
        "random": (rng.normal(0, D**-0.25, (N, D)), rng.normal(0, D**-0.25, (N, D))),
        "svd": (u[:, :D] * np.sqrt(sv[:D]), vt[:D].T * np.sqrt(sv[:D])),
    }
    work = np.zeros(D, dtype=np.float32)
    res = dict(gensim=gensim.__version__, N=N, m=M_BA, R=R, L=L, window=WIN, negative=NEG, d=D,
               n_corpora=N_CORPORA, expected_positive_pairs=float(J.sum()), sets={})
    raw = {}
    corpus_seeds = rng.integers(0, 2**32, N_CORPORA)
    for name, (Uin, Vout) in sets.items():
        t0 = time.perf_counter()
        x = (Uin.astype(np.float32) @ Vout.astype(np.float32).T)  # row: input (context), col: output (center)
        formula = float((J * gensim_loss_terms(x) + Nn * gensim_loss_terms(-x)).sum())
        t_formula = time.perf_counter() - t0
        model.wv.vectors[:] = Uin[order].astype(np.float32)
        model.syn1neg[:] = Vout[order].astype(np.float32)
        before = model.wv.vectors.copy()
        t0 = time.perf_counter()
        losses = []
        for cs in corpus_seeds:
            sent = keys[walks(indptr, indices, np.random.default_rng(cs))]
            total = 0.0
            for b in range(0, len(sent), BATCH):
                model.running_training_loss = 0.0
                train_batch_sg(model, sent[b:b + BATCH].tolist(), 0.0, work, True)
                total += model.running_training_loss
            losses.append(total)
        t_mc = time.perf_counter() - t0
        losses = np.array(losses)
        raw[name] = losses
        raw[name + '_formula'] = np.array(formula)
        mean, se = losses.mean(), losses.std(ddof=1) / np.sqrt(len(losses))
        diff = formula - mean
        res["sets"][name] = dict(
            formula=formula, gensim_mean=float(mean), gensim_se=float(se), diff=float(diff),
            diff_in_se=float(diff / se), rel_diff=float(diff / mean),
            frac_scores_outside_6=float((np.abs(x) >= 6).mean()),
            vectors_unchanged=bool(np.array_equal(before, model.wv.vectors)),
            passed=bool(abs(diff) <= 3 * se and abs(diff) <= 1e-3 * mean),
            formula_s=t_formula, gensim_mc_s=t_mc)
        print(name, json.dumps(res["sets"][name], indent=1), flush=True)
    res["timing"] = timing
    res["passed"] = all(s["passed"] for s in res["sets"].values())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "loss_check.npz", **raw)
    (OUT / "loss_check.json").write_text(json.dumps(res, indent=1))
    print("PASS" if res["passed"] else "FAIL", timing)


if __name__ == "__main__":
    main()
