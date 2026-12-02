"""Curvature-weighted saturation prediction (analysis/ba_turnover_theory.md), written before test training.

For (seed, alpha, E, W): corpus noise A, realized curvature h = (C + Neg) sigma(a) sigma(-a), T = A/h,
A = P S Q^T; logistic f_k = 1/(1 + (4|t_k|/g_k) e^{-2 s_k tau}) with t_k = P_k^T T Q_k, g_k = ||P_k^T U0||^2;
active modes f_k > 1/2. Y* = P_on B Q_on^T minimizing sum h (Y - T)^2, solved by conjugate gradients.
Predicted o_i^2 = squared rows of Y*'s balanced left factor.
Usage: .venv-toy/bin/python scripts/ba_mechanism/weighted_predict.py SEED ALPHA E W
Output: results/ba_mechanism/wpred_s{SEED}_a{ALPHA}_E{E}_W{W}.npz
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_sgns import K, MIN_ALPHA, OUT, counts, degrees, optimum_scores, walks  # noqa: E402

N, D = 2000, 100


def predict(seed, alpha, E, W, iters=300):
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
    f = 1 / (1 + (4 * np.abs(t) / g) * np.exp(-2 * S * tau))
    on = np.flatnonzero(f > 0.5)
    Pn, Qn = P[:, on], Qt[on].T
    op = lambda B: Pn.T @ (h * (Pn @ B @ Qn.T)) @ Qn  # noqa: E731
    rhs = Pn.T @ A @ Qn
    B = np.zeros_like(rhs)
    r = rhs - op(B)
    p = r.copy()
    rr = (r * r).sum()
    for _ in range(iters):
        Ap = op(p)
        alpha_cg = rr / (p * Ap).sum()
        B += alpha_cg * p
        r -= alpha_cg * Ap
        rr_new = (r * r).sum()
        if rr_new < 1e-12 * (rhs * rhs).sum():
            break
        p = r + (rr_new / rr) * p
        rr = rr_new
    L, R = Pn @ B, Qn
    ql, rl = np.linalg.qr(L)
    qr_, rr2 = np.linalg.qr(R)
    u, sv, _ = np.linalg.svd(rl @ rr2.T)
    o2 = ((ql @ u * np.sqrt(sv)) ** 2).sum(1)
    return deg, o2, len(on), tau


if __name__ == "__main__":
    seed, alpha, E, W = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    deg, o2, m, tau = predict(seed, alpha, E, W)
    out = OUT.parent / f"wpred_s{seed}_a{alpha:g}_E{E}_W{W}.npz"
    np.savez_compressed(out, degree=deg, o2_pred=o2, modes_on=m, tau=tau)
    print(f"seed {seed} alpha {alpha} E {E} W {W}: active modes {m}, median o2 {np.median(o2):.4f} -> {out.name}", flush=True)
