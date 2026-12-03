"""Minimal end-to-end model of the flat (memorized-noise) part, from the degree sequence alone.

Spec, assumptions and rules: analysis/ba_turnover_theory.md, "Minimal model, end to end".
Quadratic flow of the free part with a Gaussian surrogate noise matrix A (variance profile from the
degree sequence and Gensim settings), separable curvature h_ij = r_i c_j, Gensim's init and
learning-rate schedule, and a step-size cap of the implicit-drift form scaled by one constant c:
    dU/dtau = A V - D_r U (V^T D_c V) - Gu U,   dV/dtau = A^T U - D_c V (U^T D_r U) - Gv V.
Linear parts are integrated exactly per row in the eigenbasis of the Gram matrix (Lie splitting).
Output: results/ba_mechanism/minimal/<setting>_c<c>_s<seed>.npz (degree, o2 at snapshots, tau)
Optional S (chunks per epoch): within-epoch forcing, chunk c of every epoch driven by the same
Gaussian Z_c times sqrt(S) (the epoch noise is the chunk average); S = 1 is the uniform flow.
Run: .venv-toy/bin/python -I scripts/ba_mechanism/minimal_model.py SETTING C SEED [S]
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ba_mechanism/minimal"
K, W, L, MIN_ALPHA = 5, 10, 80, 1e-4
SETTINGS = {  # window, exponent, sample, d, E, alpha
    "defaults_E5": (5, 0.75, 1e-3, 100, 5, 0.025),
    "defaults_E10": (5, 0.75, 1e-3, 100, 10, 0.025),
    "defaults_E20": (5, 0.75, 1e-3, 100, 20, 0.025),
    "half_alpha_E5": (5, 0.75, 1e-3, 100, 5, 0.0125),
    "pnas": (1, 1.0, 0.0, 300, 5, 0.025),
    "sw": (10, 0.75, 1e-4, 100, 20, 0.025),
}
SNAPS = 40


def keep_probability(counts, sample):
    if sample == 0:
        return np.ones_like(counts)
    t = sample * counts.sum()
    return np.minimum(1.0, (np.sqrt(counts / t) + 1) * (t / counts))


def inputs(setting, seed):
    window, exponent, sample, d, E, alpha = SETTINGS[setting]
    deg = np.load(ROOT / f"data/derived/step0/ba_walks_s{seed}.npz")["strength"].astype(float)
    w = (window + 1 - np.arange(1, window + 1)) / window
    tok = W * L * len(deg) * deg / deg.sum()
    kept = tok * keep_probability(tok, sample)
    pi = kept / kept.sum()
    q = tok**exponent / (tok**exponent).sum()
    a = np.log(pi / (K * q * (1 - pi)))
    sa, sma = 1 / (1 + np.exp(-a)), 1 / (1 + np.exp(a))
    r, c = 2 * w.sum() * kept, K * q * sa
    std = sma * np.sqrt(2 * (w**2).sum() * pi)  # column factor; row factor sqrt(kept)
    beta_u = (pi * sma**2).sum() + K * (q * sa**2).sum()
    gu, gv = 0.5 * beta_u * r, 0.5 * (r * sma**2 + K * q * r.sum() * sa**2)
    return deg, r, c, np.sqrt(kept), std, gu, gv, d, E, alpha


def tau_of_f(f, E, alpha):
    return E * (alpha * f - (alpha - MIN_ALPHA) * f**2 / 2)


def balanced_o2(U, V):
    qu, ru = torch.linalg.qr(U)
    qv, rv = torch.linalg.qr(V)
    a, s, _ = torch.linalg.svd(ru @ rv.T)
    return ((qu @ a * s.sqrt()) ** 2).sum(1)


def run(setting, cap, seed, S=1):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    deg, r, c, rowf, colf, gu, gv, d, E, alpha = inputs(setting, seed)
    n, p = len(deg), d - 1
    g = torch.Generator().manual_seed(seed)
    stdm = (torch.tensor(rowf, dtype=torch.float32)[:, None] * torch.tensor(colf, dtype=torch.float32)[None, :]).to(dev)
    A = torch.randn(n, n, generator=g).to(dev) * stdm
    U = ((torch.rand(n, p, generator=g) - 0.5) / d).to(dev)
    V = torch.zeros(n, p, device=dev)
    rt, ct = (torch.tensor(x, dtype=torch.float32, device=dev) for x in (r, c))
    gut, gvt = (torch.tensor(cap * x, dtype=torch.float32, device=dev) for x in (gu, gv))
    v = torch.randn(n, device=dev)
    for _ in range(30):  # power iteration for the largest singular value of A
        v = A.T @ (A @ v)
        v = v / v.norm()
    smax = float((A @ v).norm())
    f_grid = np.linspace(0, 1, 20001)
    tau_grid = tau_of_f(f_grid, E, alpha)
    tau_end, dt = tau_grid[-1], 0.02 / (smax * np.sqrt(S))
    gz = torch.Generator(device=dev)
    chunk = None
    if S > 1:  # within-epoch forcing: chunk c of every epoch uses the same Z_c (fixed corpus order)
        del A
        bounds = tau_of_f(np.arange(E * S + 1) / (E * S), E, alpha)
    snap_tau = np.linspace(0, tau_end, SNAPS + 1)[1:]
    o2s, tau, k = [], 0.0, 0
    while tau < tau_end - 1e-12:
        h = min(dt, tau_end - tau)
        if S > 1:
            j = min(int(np.searchsorted(bounds, tau, side="right")) - 1, E * S - 1)
            h = min(h, bounds[j + 1] - tau) if bounds[j + 1] - tau > 1e-15 else h
            if j % S != chunk:
                chunk = j % S
                gz.manual_seed(1_000_003 * seed + chunk)
                A = torch.randn(n, n, generator=gz, device=dev) * stdm * np.sqrt(S)
        eta = alpha - (alpha - MIN_ALPHA) * np.interp(tau + h / 2, tau_grid, f_grid)
        for side in (0, 1):
            X, Y, rate, other, gam = (U, V, rt, ct, gut) if side == 0 else (V, U, ct, rt, gvt)
            gram = Y.T @ (other[:, None] * Y)
            lam, Q = torch.linalg.eigh(gram)
            b = ((A @ Y) if side == 0 else (A.T @ Y)) @ Q
            mu = rate[:, None] * lam.clamp(min=0)[None, :] + eta * gam[:, None]
            e = torch.exp(-mu * h)
            phi = torch.where(mu * h > 1e-6, (1 - e) / mu.clamp(min=1e-30), torch.full_like(mu, h))
            Xn = ((X @ Q) * e + b * phi) @ Q.T
            if side == 0:
                U = Xn
            else:
                V = Xn
        tau += h
        k += 1
        while len(o2s) < len(snap_tau) and tau >= snap_tau[len(o2s)] - 1e-12:
            o2s.append(balanced_o2(U.cpu().double(), V.cpu().double()).numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{setting}_c{cap:g}{f'_S{S}' if S > 1 else ''}_s{seed}.npz", degree=deg, o2=np.array(o2s), tau=snap_tau,
                        steps=k, smax=smax)
    print(f"{setting} c={cap:g} S={S} s{seed}: {k} steps, smax {smax:.1f}, median o2 end {np.median(o2s[-1]):.3f}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
