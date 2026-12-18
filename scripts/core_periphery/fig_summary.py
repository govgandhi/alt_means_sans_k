"""Core-periphery summary figure: (a) the graph (cores on a ring; one example probe per m highlighted,
other probes grey), (b) specificity vs m (computed from the graph, before any optimum), (c) optimal norm
vs m, (d) optimal norm vs specificity. Circles / triangles = the two probe copies.

Input:  results/core_periphery/[CP_VARIANT/]graph.npz, precheck.npz, target.npz, opt_d100_s{0,1,2}.npz
Run:    [CP_VARIANT=balanced] .venv/bin/python scripts/core_periphery/fig_summary.py
Out:    results/core_periphery/[CP_VARIANT/]summary.png
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

OUT = Path(__file__).resolve().parents[2] / "results/core_periphery" / os.environ.get("CP_VARIANT", "")

t, z = np.load(OUT / "target.npz"), np.load(OUT / "precheck.npz")
m_of, probes, kl = t["m"], t["probes"], z["kl"]
norm = np.mean([np.linalg.norm(np.load(OUT / f"opt_d100_s{s}.npz")["U"], axis=1)[probes] for s in range(3)], axis=0)
copy = np.arange(len(probes)) % 2 if os.environ.get("CP_VARIANT") != "four" else np.zeros(len(probes), int)
M_LIST = sorted(set(m_of.tolist()))
rng = np.random.default_rng(0)

A = sp.csr_array(sp.load_npz(OUT / "graph.npz"))
comm, n_core = t["comm"], probes.min()
C = comm[:n_core].max() + 1
NC = n_core // C
pos = np.zeros((A.shape[0], 2))
for k in range(C):
    centre = 3 * np.array([np.cos(2 * np.pi * k / C), np.sin(2 * np.pi * k / C)])
    ang = 2 * np.pi * np.arange(NC) / NC
    pos[k * NC:(k + 1) * NC] = centre + 0.35 * np.c_[np.cos(ang), np.sin(ang)]
nbrs = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(A.shape[0])]
for a_, i in enumerate(probes):
    c = pos[nbrs[i]].mean(0)
    pos[i] = c * (1.25 if m_of[a_] == 1 else 1.0) + rng.normal(0, 0.06, 2)
example = {mm: probes[np.flatnonzero(m_of == mm)[0]] for mm in M_LIST}

fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
ga, ax = ax[0], ax[1:]
for k in range(C):
    ga.add_patch(plt.Circle(pos[k * NC:(k + 1) * NC].mean(0), 0.42, color="0.85", zorder=0))
ga.scatter(*pos[:n_core].T, s=2, color="0.4", zorder=1)
ga.scatter(*pos[probes].T, s=3, color="0.7", zorder=1)
for x, mm in enumerate(M_LIST):
    i = example[mm]
    for j in nbrs[i]:
        ga.plot(*pos[[i, j]].T, color=f"C{x}", lw=0.8, zorder=2)
    ga.scatter(*pos[i], s=30, color=f"C{x}", zorder=3, label=f"probe, m={mm}")
ga.set_aspect("equal")
ga.axis("off")
ga.legend(fontsize=7, loc="upper left", bbox_to_anchor=(-0.05, 1.0), frameon=False)
ga.set_title(f"(a) {C} clique cores (grey), {len(probes)} probes", fontsize=9, loc="left")
for a, y, lab in ((ax[0], kl, "specificity KL(p_i || q)"), (ax[1], norm, "optimal norm (d=100)")):
    for x, mm in enumerate(M_LIST):
        for c, mk in ((0, "o"), (1, "^")):
            s = (m_of == mm) & (copy == c)
            a.scatter(x + rng.uniform(-0.15, 0.15, s.sum()), y[s], s=12, alpha=0.6, color="C0", marker=mk)
        a.hlines(np.median(y[m_of == mm]), x - 0.3, x + 0.3, color="k")
    a.set_xticks(range(len(M_LIST)), [str(mm) for mm in M_LIST])
    a.set_xlabel("communities touched, m")
    a.set_ylabel(lab)
for x, mm in enumerate(M_LIST):
    for c, mk in ((0, "o"), (1, "^")):
        s = (m_of == mm) & (copy == c)
        ax[2].scatter(kl[s], norm[s], s=12, color=f"C{x}", marker=mk, label=f"m={mm}" if c == 0 else None)
ax[2].set_xlabel("specificity KL(p_i || q)")
ax[2].set_ylabel("optimal norm (d=100)")
ax[2].legend(fontsize=8)
for a, letter, title in zip(ax, "bcd", ("expected: falls with m (from the graph)", "found: optimal norm", "norm vs specificity")):
    a.set_title(f"({letter}) {title}", fontsize=9, loc="left")
fig.suptitle(f"{len(probes)} probes of degree {int(A[[probes[0]]].sum())} on {C} clique cores of {NC}; W=5, Gensim defaults; balanced gauge", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "summary.png", dpi=150)
