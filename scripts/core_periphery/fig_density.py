"""Core-periphery constructions side by side. Top row: the graph (clique cores as grey discs on a ring,
probes as grey dots, one example probe per m drawn with its edges) and a description of the construction
(from precheck.py). Middle row: specificity KL(p_i || q) by communities touched m. Bottom row: optimal
norm (d=100, balanced gauge, mean of starts 0-2) by m. Violins with every probe overlaid. Fourth row: Oyama et al.
(arXiv 2212.09663, read 2026-12-11) Eq. (12), 2 KL(p_i || p) ~ u_hat^T G u_hat, computed at the optimum (function oyama),
with the plain squared norm for comparison.

Input:  results/core_periphery/{,balanced,disjoint,four}/graph.npz, target.npz, precheck.npz, opt_d100_s{0,1,2}.npz
Run:    .venv/bin/python scripts/core_periphery/fig_density.py
Out:    results/core_periphery/density_all.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2] / "results/core_periphery"
VARIANTS = (
    ("", "(a) random attachment",
     "20 cores, each a clique of 20\nno core-core edges\n160 probes, degree 6, m = 1,2,3,6\n"
     "6/m edges to random nodes\nof each touched core\nprobes may share core nodes;\ncore degrees uneven"),
    ("balanced", "(b) balanced",
     "20 cores, each a clique of 24\nno core-core edges\n160 probes, degree 6, m = 1,2,3,6\n"
     "edges fill cores round-robin:\nevery core node gets 2 probe\nedges (equal core degrees)"),
    ("disjoint", "(c) disjoint",
     "20 cores, each a clique of 48\nno core-core edges\n160 probes, degree 6, m = 1,2,3,6\n"
     "every core node gets 1 probe\nedge: no two probes share\na core node"),
    ("four", "(d) four cores",
     "4 cores, each a clique of 150\nevery core node has 1 edge to\nanother core (equal matchings)\n"
     "120 probes, degree 4, m = 1,2,4\n4/m edges per touched core,\neach to an unused core node"),
)


def draw_graph(a, v: str, title: str, text: str) -> None:
    rng = np.random.default_rng(0)
    A = sp.csr_array(sp.load_npz(ROOT / v / "graph.npz"))
    t = np.load(ROOT / v / "target.npz")
    m_of, probes, comm = t["m"], t["probes"], t["comm"]
    n_core = probes.min()
    C = comm[:n_core].max() + 1
    NC = n_core // C
    pos = np.zeros((A.shape[0], 2))
    for k in range(C):
        centre = 3 * np.array([np.cos(2 * np.pi * k / C), np.sin(2 * np.pi * k / C)])
        ang = 2 * np.pi * np.arange(NC) / NC
        pos[k * NC:(k + 1) * NC] = centre + 0.35 * np.c_[np.cos(ang), np.sin(ang)]
        a.add_patch(plt.Circle(centre, 0.42, color="0.85", zorder=0))
    nbrs = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(A.shape[0])]
    for x, i in enumerate(probes):
        pos[i] = pos[nbrs[i]].mean(0) * (1.25 if m_of[x] == 1 else 1.0) + rng.normal(0, 0.06, 2)
    if C == 4:  # a sample of the core-core matching edges
        for i in rng.choice(n_core, 40, replace=False):
            j = [j for j in nbrs[i] if j < n_core and comm[j] != comm[i]][0]
            a.plot(*pos[[i, j]].T, color="0.6", lw=0.4, zorder=0)
    a.scatter(*pos[probes].T, s=3, color="0.6", zorder=1)
    for x, m in enumerate(sorted(set(m_of.tolist()))):
        i = probes[np.flatnonzero(m_of == m)[0]]
        for j in nbrs[i]:
            a.plot(*pos[[i, j]].T, color=f"C{x + 1}", lw=0.8, zorder=2)
        a.scatter(*pos[i], s=30, color=f"C{x + 1}", zorder=3, label=f"m={m}")
    a.set_aspect("equal")
    a.axis("off")
    a.set_xlim(-4, 9.5)
    a.set_ylim(-4.3, 4)
    a.text(4.3, 0, text, fontsize=7.5, va="center")
    a.legend(fontsize=7, loc="lower left", frameon=False, ncol=4, columnspacing=0.6, handletextpad=0.2)
    a.set_title(title, fontsize=10, loc="left")


A_EFF = 83 * 0.012  # optimum.py


def oyama(v: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oyama et al. (arXiv 2212.09663) Eqs. (2), (12) at our optimum, for the probes: 2 KL(p_i || p) with p the
    context marginal (their Sec. 3.2), and A_EFF^2 u_hat^T G u_hat with u_hat = u - sum_w p(w) u_w and
    G = sum_j p(j) (v_j - v_bar)(v_j - v_bar)^T (gauge-invariant; mean of starts 0-2); also plain ||u||^2."""
    J, probes = (t := np.load(ROOT / v / "target.npz"))["J"], t["probes"]
    pw, pc = J.sum(1) / J.sum(), J.sum(0) / J.sum()
    pi = J[probes] / J[probes].sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl2 = 2 * np.where(pi > 0, pi * np.log(pi / pc), 0).sum(1)
    quad, sq = [], []
    for s in range(3):
        o = np.load(ROOT / v / f"opt_d100_s{s}.npz")
        U, V = o["U"], o["V"]
        uh, vh = U[probes] - pw @ U, V - pc @ V
        G = (vh * pc[:, None]).T @ vh
        quad.append(A_EFF ** 2 * np.einsum("id,de,ie->i", uh, G, uh))
        sq.append((U[probes] ** 2).sum(1))
    return kl2, np.mean(quad, 0), np.mean(sq, 0)


fig, ax = plt.subplots(5, 4, figsize=(18, 18.5))
for r in (1, 2, 3, 4):
    for a in ax[r, 1:]:
        a.sharey(ax[r, 0])
for g, ak, an, ao, aq, (v, title, text) in zip(*ax, VARIANTS):
    draw_graph(g, v, title, text)
    t, z = np.load(ROOT / v / "target.npz"), np.load(ROOT / v / "precheck.npz")
    m_of, probes = t["m"], t["probes"]
    norm = np.mean([np.linalg.norm(np.load(ROOT / v / f"opt_d100_s{s}.npz")["U"], axis=1)[probes] for s in range(3)], axis=0)
    M = sorted(set(m_of.tolist()))
    for a, y in ((ak, z["kl"]), (an, norm)):
        a.violinplot([y[m_of == m] for m in M], showmedians=True)
        for x, m in enumerate(M, 1):
            a.scatter(x + np.random.default_rng(x).uniform(-0.08, 0.08, (m_of == m).sum()), y[m_of == m], s=4, color="k", alpha=0.4)
        a.set_xticks(range(1, len(M) + 1), [str(m) for m in M])
        a.set_xlabel("communities touched m")
    kl2, quad, sq = oyama(v)
    for x, m in enumerate(M):
        s_ = m_of == m
        ao.scatter(kl2[s_], sq[s_], s=8, color=f"C{x + 1}", alpha=0.6, label=f"m={m}")
        aq.scatter(kl2[s_], quad[s_], s=8, color=f"C{x + 1}", alpha=0.6, label=f"m={m}")
    aq.plot([0, 7], [0, 7], "k--", lw=0.8, label="equality (Oyama)")
    for a, y in ((ao, sq), (aq, quad)):
        a.set_title(f"Spearman with 2KL: {spearmanr(kl2, y)[0]:.2f}", fontsize=8, loc="left")
        a.set_xlabel("2 KL(p_i || p)   (Oyama's KL: p = context marginal)")
        a.set_xlim(0, 7)
        a.legend(fontsize=7, loc="upper left")
ax[1, 0].set_ylabel("specificity KL(p_i || q)\n(from the graph)")
ax[2, 0].set_ylabel("optimal norm\n(d=100, balanced gauge)")
ax[3, 0].set_ylabel("plain optimal ||u||^2\n(balanced gauge)")
ax[4, 0].set_ylabel("Oyama Eq. 12: A^2 u_hat^T G u_hat\n(centred u, metric G; gauge-free)")
fig.suptitle("Top: construction (grey discs = clique cores, grey dots = probes, coloured = one example probe per m). "
             "Rows 2-3: specificity and optimal norm (exact expected-loss minimum, no training). "
             "\nRow 4: plain squared optimal norm vs Oyama's KL. Row 5: Oyama et al. predict 2KL = u_hat^T G u_hat (dashed). W=5, Gensim defaults", fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "density_all.png", dpi=150)
