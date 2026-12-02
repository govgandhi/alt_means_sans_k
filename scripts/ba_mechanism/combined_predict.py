"""Uniform rule: every corpus noise mode grows logistically toward the curvature-weighted fixed point.

c_k(tau) = c*_k / (1 + (4 c*_k / g_k) e^{-2 s_k tau}), with c*_k = P_k^T Y_w Q_k and Y_w the
curvature-weighted least-squares fit (realized h) over the grown subspace {k : unweighted logistic
f_k > 0.05}. Node o_i^2 = sum_k |c_k| P_ik^2. No fitted constants.
Usage: .venv-toy/bin/python scripts/ba_mechanism/combined_predict.py SEED ALPHA E W
Output: results/ba_mechanism/cpred_s{SEED}_a{ALPHA}_E{E}_W{W}.npz
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_sgns import K, MIN_ALPHA, OUT, counts, degrees, optimum_scores, walks  # noqa: E402

N, D = 2000, 100


def weighted_fit(P, Qt, h, A, on, iters=400):
    Pn, Qn = P[:, on], Qt[on].T
    op = lambda B: Pn.T @ (h * (Pn @ B @ Qn.T)) @ Qn  # noqa: E731
    rhs = Pn.T @ A @ Qn
    B = np.zeros_like(rhs)
    r = rhs.copy()
    p = r.copy()
    rr = (r * r).sum()
    for _ in range(iters):
        Ap = op(p)
        step = rr / (p * Ap).sum()
        B += step * p
        r -= step * Ap
        new = (r * r).sum()
        if new < 1e-12 * (rhs * rhs).sum():
            break
        p = r + (new / rr) * p
        rr = new
    return B


def predict(seed, alpha, E, W):
    deg = degrees(N, seed)
    C, tok = counts(walks(deg, W, np.random.default_rng(9000 + seed)), N)
    q = tok**0.75 / (tok**0.75).sum()
    a = optimum_scores(tok, collision=False)
    Neg = K * np.outer(C.sum(1), q)
    A = C * expit(-a)[None, :] - Neg * expit(a)[None, :]
    h = (C + Neg) * (expit(a) * expit(-a))[None, :]
    P, S, Qt = np.linalg.svd(A)
    t = np.einsum("ik,ij,kj->k", P, A / h, Qt)
    U0 = ((torch.rand(N, D, generator=torch.Generator().manual_seed(seed)) - 0.5) / D).double().numpy()
    g = ((P.T @ U0) ** 2).sum(1)
    tau = E * (alpha + MIN_ALPHA) / 2
    f0 = 1 / (1 + (4 * np.abs(t) / g) * np.exp(-2 * S * tau))
    on = np.flatnonzero(f0 > 0.05)
    B = weighted_fit(P, Qt, h, A, on)
    cstar = np.zeros(N)
    cstar[on] = np.abs(np.diag(B))
    c = np.where(cstar > 0, cstar / (1 + (4 * cstar / g) * np.exp(-2 * S * tau)), 0.0)
    o2 = (c[None, :] * P**2).sum(1)
    return deg, o2, len(on), tau


if __name__ == "__main__":
    seed, alpha, E, W = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    deg, o2, m, tau = predict(seed, alpha, E, W)
    out = OUT.parent / f"cpred_s{seed}_a{alpha:g}_E{E}_W{W}.npz"
    np.savez_compressed(out, degree=deg, o2_pred=o2, modes_on=m, tau=tau)
    print(f"seed {seed} alpha {alpha} E {E} W {W}: grown modes {m}, median o2 {np.median(o2):.4f} -> {out.name}", flush=True)
