"""Exact theory for the S1 (hyperbolic) panel of the structure + residual split.

Not the reference target. It starts walks stationary and ignores subsampling; the corpus we
train on starts 10 walks at every node and subsamples. Use scripts/sampled_target/target.py
(expected_counts) for any expected pair counts (2026-12-05: on BlogCatalog, stationary starts
undercount degree-1 nodes' pairs by 42%; specificity is unaffected).

No training. For an expected graph Omega, the expected SGNS loss of Gensim (window 5 with
shrink_windows, walks of length 80 started stationary, k = 5 negatives drawn as count^e, the
negative equal to the context skipped) is

    loss(U, V) = -sum_ij [ J_ij log s(u_i.v_j) + k q_j (M_i - J_ij) log s(-u_i.v_j) ],
    J_ij = pi_i sum_r rho_r (L - r) (P^r)_ij,  M_i = sum_j J_ij,  q_j ∝ (pi_j)^e,

whose unconstrained optimum is X*_ij = log(J_ij / (k q_j (M_i - J_ij))) (Levy-Goldberg).
For a target that is not rank <= d, the d-dimensional optimum is found by full-batch L-BFGS on
this exact loss (no sampling) and put in the balanced gauge.

Stages:
  validate   the solver on the expected DCSBM of scripts/split/dcsbm.py, whose exact answer is
             known (rank 3, block norms n_a) -> results/split/s1/validate_dcsbm.json
  theory     S1 graph, exact X*, rank-d optimum from two inits -> results/split/s1/theory.{npz,json,png}
Run: .venv-toy/bin/python -I scripts/split/s1_theory.py STAGE   (needs torch with MPS)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcsbm import D, K, L, N, NEG, OUT, RHO, WIN, balanced, graph  # noqa: E402

S1 = OUT / "s1"
EXPONENT = 0.75
# S1 parameters (Serrano, Krioukov, Boguna 2008): kappa Pareto with pdf ~ kappa^-3 on kappa >= 5
# (mean hidden degree 10), beta = 2.5, mu set so the expected degree of node i is ~ kappa_i.
BETA, KAPPA0, MEAN_K = 2.5, 5.0, 10.0


def target(Omega: np.ndarray, e: float = EXPONENT):
    d = Omega.sum(1)
    P = Omega / d[:, None]
    pi = d / d.sum()
    mix, Pr = np.zeros_like(P), np.eye(len(d))
    for r in range(1, WIN + 1):
        Pr = Pr @ P
        mix += RHO[r - 1] * (L - r) * Pr
    J = pi[:, None] * mix
    J /= J.sum()
    M = J.sum(1)
    q = pi**e
    q /= q.sum()
    Nn = NEG * q[None, :] * (M[:, None] - J)
    with np.errstate(divide="ignore"):
        X = np.log(J) - np.log(Nn)
    return J, Nn, X, d


def solve(J, Nn, d=D, seed=0, maxiter=5000):
    n = len(J)
    J32, N32 = J, Nn

    def f(z):
        U, V = z[: n * d].reshape(n, d), z[n * d:].reshape(n, d)
        X = U @ V.T
        loss = -(J32 * log_expit(X) + N32 * log_expit(-X)).sum()
        G = -J32 * expit(-X) + N32 * expit(X)
        return float(loss), np.concatenate([(G @ V).ravel(), (G.T @ U).ravel()])

    z0 = np.random.default_rng(seed).normal(0, 0.01, 2 * n * d)  # small init: no leftover init mass
    t = time.time()
    res = minimize(f, z0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxcor=20, gtol=1e-12, ftol=1e-15))
    z = res.x
    U, V = z[: n * d].reshape(n, d), z[n * d:].reshape(n, d)
    info = dict(nit=int(res.nit), loss=float(res.fun), grad_inf=float(np.abs(res.jac).max()), seconds=round(time.time() - t))
    return (*balanced(U, V), info)


def solve_torch(J, Nn, d=D, seed=0, maxiter=6000):
    """Same exact loss as solve(), full-batch L-BFGS on the Apple GPU (float32). solve() in float64
    took 20 h on the DCSBM check; this is the version used for S1 once it passes the same check."""
    import torch
    dev = torch.device("mps")
    n = len(J)
    Jt, Nt = torch.tensor(J, dtype=torch.float32, device=dev), torch.tensor(Nn, dtype=torch.float32, device=dev)
    g = torch.Generator().manual_seed(seed)
    U = (0.01 * torch.randn(n, d, generator=g)).to(dev).requires_grad_()
    V = (0.01 * torch.randn(n, d, generator=g)).to(dev).requires_grad_()
    scale = float(n) ** 2 / float(Jt.sum() + Nt.sum())  # O(1) per entry

    def lossf():
        X = U @ V.T
        return -(Jt * torch.nn.functional.logsigmoid(X) + Nt * torch.nn.functional.logsigmoid(-X)).sum() * scale

    t = time.time()
    adam = torch.optim.Adam([U, V], lr=1e-2)  # warm-up: L-BFGS stalls at the near-zero saddle of a small init
    for _ in range(500):
        adam.zero_grad()
        lossf().backward()
        adam.step()
    opt = torch.optim.LBFGS([U, V], lr=1, max_iter=200, history_size=50, tolerance_grad=1e-9,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = lossf()
        loss.backward()
        return loss

    nit, prev = 0, np.inf
    while nit < maxiter:
        opt.step(closure)
        nit += 200
        cur = float(closure().detach())
        if prev - cur < 1e-9 * abs(cur):
            break
        prev = cur
    gmax = float(max(U.grad.abs().max(), V.grad.abs().max()))
    info = dict(lbfgs_iter_budget_used=nit, loss=cur / scale, grad_inf_scaled=gmax, seconds=round(time.time() - t))
    Un, Vn = U.detach().cpu().double().numpy(), V.detach().cpu().double().numpy()
    return (*balanced(Un, Vn), info)


SOLVER = solve_torch


def validate():
    theta, g, B = graph()
    Omega = np.outer(theta, theta) * B[np.ix_(g, g)]
    J, Nn, X, _ = target(Omega)
    R = np.load(OUT / "dcsbm_theory.npz")["R"]
    Ub, Vb, info = SOLVER(J, Nn)
    n_a = np.load(OUT / "dcsbm_theory.npz")["n_a"]
    s = np.linalg.svd(Ub, compute_uv=False)
    W = J + Nn
    res = dict(info=info,
               target_vs_dcsbm_closed_form_max_abs=float(np.abs(X - R[g]).max()),
               product_vs_Xstar_weighted_rms=float(np.sqrt((W * (Ub @ Vb.T - X) ** 2).sum() / W.sum())),
               centre_norm_median_by_block=[float(np.median(np.linalg.norm(Ub[g == a], axis=1))) for a in range(K)],
               n_a_exact=n_a.tolist(), singular_values_top6=s[:6].round(4).tolist())
    S1.mkdir(parents=True, exist_ok=True)
    (S1 / f"validate_dcsbm_{SOLVER.__name__}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def s1_graph():
    rng = np.random.default_rng(0)
    kappa = KAPPA0 * (1 - rng.random(N)) ** (-1 / 2.0)
    ang = rng.random(N) * 2 * np.pi
    R = N / (2 * np.pi)
    mu = BETA * np.sin(np.pi / BETA) / (2 * np.pi * MEAN_K)
    dang = np.abs(ang[:, None] - ang[None, :])
    dang = np.minimum(dang, 2 * np.pi - dang)
    Omega = 1 / (1 + (R * dang / (mu * np.outer(kappa, kappa))) ** BETA)
    np.fill_diagonal(Omega, 0)
    return kappa, ang, Omega


def theory():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kappa, ang, Omega = s1_graph()
    J, Nn, X, deg = target(Omega)
    sols = [SOLVER(J, Nn, seed=s) for s in (0, 1)]
    (U0, V0, i0), (U1, V1, i1) = sols
    cn0, cn1 = np.linalg.norm(U0, axis=1), np.linalg.norm(U1, axis=1)
    vn0 = np.linalg.norm(V0, axis=1)
    W = J + Nn
    sv = np.linalg.svd(X - X.mean(), compute_uv=False)
    S1.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(S1 / "theory.npz", kappa=kappa, ang=ang, degree=deg, U=U0, V=V0, U_init1=U1, V_init1=V1)
    lk = np.log(deg)
    res = dict(solver=[i0, i1], degree_range=[float(deg.min()), float(deg.max())],
               inits_centre_norm_max_rel_diff=float(np.abs(cn0 / cn1 - 1).max()),
               product_vs_Xstar_weighted_rms=float(np.sqrt((W * (U0 @ V0.T - X) ** 2).sum() / W.sum())),
               centre_norm_spearman_degree=float(__import__("scipy.stats").stats.spearmanr(cn0, deg)[0]),
               Xstar_singular_values_1_5_50_100_200=[float(sv[i]) for i in (0, 4, 49, 99, 199)])
    (S1 / "theory.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    hb = dict(gridsize=60, cmap="viridis", bins="log", mincnt=1)
    ax[0].hexbin(lk, cn0, **hb)
    ax[0].set(title="theory centre norm (rank-100 optimum, balanced)", xlabel="log expected degree", ylabel="norm")
    ax[1].hexbin(lk, vn0, **hb)
    ax[1].set(title="theory context norm", xlabel="log expected degree", ylabel="norm")
    ax[2].semilogy(sv[:400], ".")
    ax[2].axvline(D, color="r", ls="--", label="d = 100")
    ax[2].legend()
    ax[2].set(title="singular values of exact target X* (centred)", xlabel="index")
    fig.suptitle("S1 model (N = 10^4, beta = 2.5, kappa ~ pdf k^-3, <k> = 10): exact theory, no training")
    fig.tight_layout()
    fig.savefig(S1 / "theory.png", dpi=120)


if __name__ == "__main__":
    {"validate": validate, "theory": theory}[sys.argv[1]]()
