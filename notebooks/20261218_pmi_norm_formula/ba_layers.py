"""Full-rank and rank-100 optima of Gensim's expected loss on the expected BA graph (seed 0, defaults, uniform starts).

Input: results/expected_graph/ba_s0/defaults/{setup.npz, target.npy} (exact J, Nn from expected_graph.py setup).
Full rank: M = log(J / Nn) entrywise; balanced norms from the SVD of M.
Rank 100: L-BFGS on sum J softplus(-x) + Nn softplus(x), warm-started from the balanced rank-100 SVD of M
(exploratory: one start, not the 3-start acceptance rule of the spec).
Run from the repo root: .venv/bin/python -I <this> OUT.npz
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path.cwd()
D, K = 100, 5
s = np.load(ROOT / "results/expected_graph/ba_s0/defaults/setup.npz")
q, degree = s["q"], s["degree"]
T = np.load(ROOT / "results/expected_graph/ba_s0/defaults/target.npy")
J, Nn = np.ascontiguousarray(T[0]), np.ascontiguousarray(T[1])
del T
n = len(q)
Ji = J.sum(1)
check = K * q[None, :] * (Ji[:, None] - J)
print("Nn == K q (J_i - J_ij): max rel err", float(np.abs(check / Nn - 1).max()), flush=True)
del check
print("J > 0 everywhere:", bool((J > 0).all()), flush=True)

M = np.log(J / Nn)
print(f"M range [{M.min():.3f}, {M.max():.3f}], share |M| > 6: {(np.abs(M) > 6).mean():.2e}", flush=True)
diag = np.diag(M).copy()
logit = np.log(np.diag(J) / (Ji - np.diag(J)))
t0 = time.time()
Q, sv, Rt = np.linalg.svd(M)
print(f"SVD {time.time() - t0:.0f}s; singular values 1-5 {np.round(sv[:5], 3)}, "
      f"s_100/s_1 {sv[99] / sv[0]:.2e}, s_101/s_1 {sv[100] / sv[0]:.2e}, "
      f"energy beyond 100: {(sv[100:]**2).sum() / (sv**2).sum():.2e}", flush=True)
l2_full = (Q**2 * sv).sum(1)
U0, V0 = Q[:, :D] * np.sqrt(sv[:D]), Rt[:D].T * np.sqrt(sv[:D])
l2_trunc = (U0**2).sum(1)
del Q, Rt

wsum = J.sum() + Nn.sum()


def f(z):
    U, V = z[: n * D].reshape(n, D), z[n * D:].reshape(n, D)
    X = U @ V.T
    sg = 1 / (1 + np.exp(-X))
    loss = (J * np.logaddexp(0, -X) + Nn * np.logaddexp(0, X)).sum() / wsum
    G = (Nn * sg - J * (1 - sg)) / wsum
    return loss, np.concatenate([(G @ V).ravel(), (G.T @ U).ravel()])


Mfull_loss = (J * np.logaddexp(0, -M) + Nn * np.logaddexp(0, M)).sum() / wsum
z0 = np.concatenate([U0.ravel(), V0.ravel()])
l_start, _ = f(z0)
t0 = time.time()
r = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "gtol": 1e-14, "ftol": 1e-16})
U, V = r.x[: n * D].reshape(n, D), r.x[n * D:].reshape(n, D)
print(f"L-BFGS {time.time() - t0:.0f}s, {r.nit} it, {r.message}; loss full-rank {Mfull_loss:.10f}, "
      f"start {l_start:.10f}, end {r.fun:.10f}; |grad|max {np.abs(r.jac).max():.2e}", flush=True)
X = U @ V.T
print(f"max |X - M| {np.abs(X - M).max():.3e}", flush=True)
Lq, Lr = np.linalg.qr(U)
_, Rr = np.linalg.qr(V)
a, sd, _ = np.linalg.svd(Lr @ Rr.T)
l2_d = ((Lq @ a) ** 2 * sd).sum(1)
np.savez(sys.argv[1], degree=degree, q=q, diagM=diag, logit=logit, degterm=-np.log(q), l2_full=l2_full,
         l2_trunc=l2_trunc, sv=sv, l2_d=l2_d, diag_d=np.einsum("ij,ij->i", U, V), Ud=U, Vd=V)
print("saved", flush=True)
