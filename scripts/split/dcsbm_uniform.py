"""Stage 1, Steps 2-3 (analysis/structure_noise_split.md): expected DCSBM with uniform walk starts.

Same graph as scripts/split/dcsbm.py (N = 10^4, K = 3, mu = 0.2, Pareto theta, seed 0). Every node
starts W walks of length L (DeepWalk's standard), so walk position 0 is uniform while later positions
follow the chain. Degree then no longer cancels from the optimum.

Exact expected pair weight (both window directions, shrink-window weights rho_r, positions 0..L-1):
  p_0(i) = 1/N,  p_t(i) = beta_t(a) theta_i / kappa_a  (t >= 1),  beta_0 = n/N,  beta_t = beta_{t-1} T
  F_r(i) = sum_{t=0}^{L-1-r} p_t(i) = 1/N + theta_i c_r(a)
  J_ij = sum_r rho_r [F_r(i) T^r_ab theta_j/kappa_b + F_r(j) T^r_ba theta_i/kappa_a]
Negatives: q_j ~ token count^0.75, count_j = sum_t p_t(j); x*_ij = log J_ij - log(k q_j (M_i - J_ij)).

Stages:
  gate        rank, structural-norm spread and norm convergence for L in LS -> dcsbm_uni_gate.json
  theory L    exact optimum, theory factors and node-level structural norms -> dcsbm_uni_theory_L{L}.npz
  corpus L S  walks for corpus seed S -> data/derived/split/dcsbm_uni_L{L}_s{S}.npz
  check L     lag-pair counts (block pair x theta tercile) in corpus seed 0 vs exact formula
  train L S   Gensim, same settings as dcsbm.py -> dcsbm_uni_vec_L{L}_s{S}.npz
Run: .venv/bin/python -I scripts/split/dcsbm_uniform.py STAGE [L] [SEED]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcsbm import D, DATA, K, N, NEG, OUT, RHO, WIN, graph  # noqa: E402

TOKENS_PER_NODE = 800
LS = (5, 10, 20, 40, 80)


def pieces(L):
    theta, g, B = graph()
    kappa = np.array([theta[g == a].sum() for a in range(K)])
    d = B @ kappa
    T = B * kappa[None, :] / d[:, None]
    n = np.bincount(g, minlength=K).astype(float)
    beta = [n / N]
    for _ in range(L):
        beta.append(beta[-1] @ T)
    beta = np.array(beta)
    Tr = [np.linalg.matrix_power(T, r) for r in range(1, WIN + 1)]
    A, P = np.zeros((K, K)), np.zeros((K, K))
    for r in range(1, min(WIN, L - 1) + 1):
        c = beta[1:L - r].sum(0) / kappa
        A += RHO[r - 1] * (c[:, None] * Tr[r - 1] / kappa[None, :] + (c[:, None] * Tr[r - 1] / kappa[None, :]).T)
        P += RHO[r - 1] * Tr[r - 1] / (N * kappa[None, :])
    count = 1 / N + theta / kappa[g] * beta[1:L, g].sum(0)
    return theta, g, A, P, count, n


def optimum(L):
    theta, g, A, P, count, n = pieces(L)
    J = np.outer(theta, theta) * A[g][:, g] + theta[None, :] * P[g][:, g] + theta[:, None] * P[g][:, g].T
    q = count**0.75
    q /= q.sum()
    M = J.sum(1, keepdims=True)
    X = np.log(J) - np.log(NEG) - np.log(q)[None, :] - np.log(M - J)
    return X, theta, g, count, J


def top_svd(X, r, seed=0):
    rng = np.random.default_rng(seed)
    Y = X @ rng.standard_normal((X.shape[1], r + 20))
    for _ in range(3):
        Y = X @ (X.T @ np.linalg.qr(Y)[0])
    Qy = np.linalg.qr(Y)[0]
    u, s, vt = np.linalg.svd(Qy.T @ X, full_matrices=False)
    return (Qy @ u)[:, :r], s[:r], vt[:r]


def degree(theta, g, count):
    return count / count.mean() * 10


def gate():
    res = {}
    for L in LS:
        X, theta, g, count, _ = optimum(L)
        U, s, _ = top_svd(X, 120)
        tot = float((X**2).sum())
        tail = {r: float(1 - (s[:r] ** 2).sum() / tot) for r in (5, 10, 20, 50, 100)}
        nrm = {r: np.sqrt((U[:, :r] ** 2) @ s[:r]) for r in (20, 100)}
        deg = degree(theta, g, count)
        e = np.logspace(np.log10(deg.min()), np.log10(deg.max()) + 1e-9, 16)
        med = [float(np.median(nrm[100][(deg >= lo) & (deg < hi)])) for lo, hi in zip(e[:-1], e[1:])
               if ((deg >= lo) & (deg < hi)).sum() >= 50]
        res[L] = {"tail_energy": tail, "sv_1_10_20_50_100": [float(s[i]) for i in (0, 9, 19, 49, 99)],
                  "norm_change_r20_vs_r100_max": float(np.max(np.abs(nrm[20] / nrm[100] - 1))),
                  "norm_bin_medians": med, "spread": float(max(med) / min(med) - 1)}
        print(L, json.dumps(res[L]), flush=True)
    (OUT / "dcsbm_uni_gate.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"gate": gate}[sys.argv[1]]()
