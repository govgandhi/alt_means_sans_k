"""Oyama et al. (arXiv 2212.09663) on our exact optima, on their own x-axis. Columns: the four core-periphery
constructions. x = 2 KL(p_i || p), p the context marginal (their KL, Sec. 3.2), from the graph alone. Rows:
  1. exact model KL: 2 KL(m_i || m_bar), m_i(j) ~ q_j exp(A u_i.v_j) (their Eq. 4 with our A_EFF), m_bar the same
     at u_bar = sum_w p(w) u_w (their Eq. 10 stand-in for u_0). Tests their model and Eq. 8, no approximation.
  2. their second-order form A^2 u_hat^T G u_hat (Eqs. 9, 12; equals the whitened ||u~||^2 of Eq. 14).
  3. our optimal squared norm ||u_i||^2, balanced gauge.
Rows 1-2: dashed line = equality, what Oyama et al. predict. Probes only, mean over starts 0-2, d = 100.

Input:  results/core_periphery/{,balanced,disjoint,four}/target.npz, precheck.npz, opt_d100_s{0,1,2}.npz
Run:    .venv/bin/python scripts/core_periphery/fig_oyama.py
Out:    results/core_periphery/oyama_compare.png, oyama_exact.png (row 1 only)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2] / "results/core_periphery"
A_EFF = 83 * 0.012  # optimum.py
VARIANTS = (("", "(a) random attachment"), ("balanced", "(b) balanced"), ("disjoint", "(c) disjoint"), ("four", "(d) four cores"))


def kl_rows(logm: np.ndarray, logref: np.ndarray) -> np.ndarray:
    return (np.exp(logm) * (logm - logref)).sum(1)


def compute(v: str) -> tuple[np.ndarray, ...]:
    t, z = np.load(ROOT / v / "target.npz"), np.load(ROOT / v / "precheck.npz")
    J, probes, q = t["J"], t["probes"], z["q"]
    pw, pc = J.sum(1) / J.sum(), J.sum(0) / J.sum()
    pi = J[probes] / J[probes].sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl2 = 2 * np.where(pi > 0, pi * np.log(pi / pc), 0).sum(1)
    exact, quad, sq = [], [], []
    for s in range(3):
        o = np.load(ROOT / v / f"opt_d100_s{s}.npz")
        U, V = o["U"], o["V"]
        ubar = pw @ U
        logit = np.log(q) + A_EFF * np.vstack([U[probes], ubar]) @ V.T
        logm = logit - logsumexp(logit, axis=1, keepdims=True)
        exact.append(2 * kl_rows(logm[:-1], logm[-1]))
        uh, vh = U[probes] - ubar, V - pc @ V
        G = (vh * pc[:, None]).T @ vh
        quad.append(A_EFF ** 2 * np.einsum("id,de,ie->i", uh, G, uh))
        sq.append((U[probes] ** 2).sum(1))
    return t["m"], kl2, np.mean(exact, 0), np.mean(quad, 0), np.mean(sq, 0)


fig, ax = plt.subplots(3, 4, figsize=(16, 11.5), sharex=True)
for r in range(3):
    for a in ax[r, 1:]:
        a.sharey(ax[r, 0])
for col, (v, title) in enumerate(VARIANTS):
    m_of, kl2, *ys = compute(v)
    for r, y in enumerate(ys):
        a = ax[r, col]
        for x, m in enumerate(sorted(set(m_of.tolist()))):
            s = m_of == m
            a.scatter(kl2[s], y[s], s=8, alpha=0.6, color=f"C{x + 1}", label=f"m={m}")
        if r < 2:
            a.plot([0, 12], [0, 12], "k--", lw=0.8)
        a.set_title((f"{title}\n" if r == 0 else "") + f"Spearman with 2KL: {spearmanr(kl2, y)[0]:.2f}", fontsize=9, loc="left")
        a.legend(fontsize=7, loc="upper left")
    ax[2, col].set_xlabel("2 KL(p_i || p)   (Oyama's KL, from the graph)")
for a in ax[:, 0]:
    a.set_xlim(0, 8)
ax[0, 0].set_ylabel("exact model KL from vectors\n2 KL(m_i || m_bar)  (Eq. 8)")
ax[1, 0].set_ylabel("Oyama's norm form\nA^2 u_hat^T G u_hat  (Eqs. 12, 14)")
ax[2, 0].set_ylabel("our optimal ||u_i||^2\n(balanced gauge)")
fig.suptitle("Oyama et al. tested on the exact optimum (d=100, mean of starts 0-2, W=5, Gensim defaults), probes only. "
             "Dashed: equality, Oyama's prediction", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "oyama_compare.png", dpi=150)

f1, a1 = plt.subplots(1, 4, figsize=(16, 4.2), sharex=True, sharey=True)
for col, (v, title) in enumerate(VARIANTS):
    m_of, kl2, exact, _, _ = compute(v)
    for x, m in enumerate(sorted(set(m_of.tolist()))):
        s = m_of == m
        a1[col].scatter(kl2[s], exact[s], s=8, alpha=0.6, color=f"C{x + 1}", label=f"m={m}")
    a1[col].plot([0, 8], [0, 8], "k--", lw=0.8)
    a1[col].set_title(f"{title}\nSpearman: {spearmanr(kl2, exact)[0]:.2f}", fontsize=9, loc="left")
    a1[col].set_xlabel("2 KL(p_i || p), from the graph")
    a1[col].legend(fontsize=7, loc="upper left")
a1[0].set_xlim(0, 8)
a1[0].set_ylim(0, 8)
a1[0].set_ylabel("2 KL(m_i || m_bar), from the vectors")
f1.tight_layout()
f1.savefig(ROOT / "oyama_exact.png", dpi=150)
