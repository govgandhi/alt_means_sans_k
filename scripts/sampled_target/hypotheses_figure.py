"""Hypotheses for the low-degree shortfall at Gensim defaults (BlogCatalog), scored on the smooth walk.

(a) H2: distance of each centre vector from its best response to the current contexts, by degree, at
    epochs 0.5-2.5 (cond_opt.npz).
(b) Freezing the walk's contexts at epoch E0 and evolving only centre vectors: error at epoch 2.5 by
    degree, for E0 = 0.1-1.0 (centre_relax_frozen_e*.npz); band = the 0.02 rule.
(c) Training-free: contexts = the optimum's from the start (centre_relax_optimal), the closed-form
    per-node linearization (row_linear_opt), against the walk, norm ratio over epochs, three degree groups.
(d) Row curvature at the row minimizer: smallest and largest eigenvalue of H_i / A by degree
    (row_linear_e0.5.npz) - rare nodes' rows are nearly flat.
Output: results/sampled_target/blog/defaults/smooth/hypotheses.png
Run: .venv/bin/python -I scripts/sampled_target/hypotheses_figure.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory import balanced_factors  # noqa: E402

BLOG = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
S = BLOG / "defaults/smooth"
d = np.load(BLOG / "defaults/setup.npz")["degree"]
o = np.load(BLOG / "defaults/opt_s0.npz", allow_pickle=True)
Us = balanced_factors(o["U"], o["V"])
ns = np.linalg.norm(Us, axis=1)
bn = lambda U, V: np.linalg.norm(balanced_factors(U, V), axis=1) / ns  # noqa: E731
w = np.load(S / "walk_K4000.npz")
ep = w["progress"] * 5
edges = 10 ** np.arange(0, np.log10(d.max()) + 0.25, 0.25)
idx = np.digitize(d, edges)
bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
bd = np.array([np.exp(np.log(d[idx == b]).mean()) for b in bins])
med = lambda y: np.array([np.median(y[idx == b]) for b in bins])  # noqa: E731

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
ax = ax.ravel()
c = np.load(S / "cond_opt.npz")
for e, col in zip(c["epochs"], plt.cm.viridis(np.linspace(0, 0.85, len(c["epochs"])))):
    ax[0].plot(bd, med(c[f"e{e}_reldist"]), "o-", color=col, ms=3, label=f"epoch {e}")
ax[0].set(xscale="log", xlabel="degree", ylabel="|u - best response| / |best response|",
          title="(a) H2 fails: rare nodes are far from their best fit to the current contexts;\nhubs sit on theirs")
ax[0].legend(fontsize=8)
s1 = int(np.argmin(abs(ep - 2.5)))
act = bn(w["U"][s1], w["V"][s1])
for e0, col in zip((0.1, 0.2, 0.3, 0.5, 1.0), plt.cm.magma(np.linspace(0.1, 0.8, 5))):
    p = bn(np.load(S / f"centre_relax_frozen_e{e0:.2f}.npz")["U"][-1], w["V"][s1])
    ax[1].plot(bd, med(p) - med(act), "o-", color=col, ms=3, label=f"contexts frozen at epoch {e0}")
ax[1].axhspan(-0.02, 0.02, color="0.85")
ax[1].set(xscale="log", xlabel="degree", ylabel="predicted - walk, norm ratio at epoch 2.5", ylim=(-0.3, 0.5),
          title="(b) Freeze contexts from epoch 0.5 on: centre vectors alone predict\nepoch 2.5 within 0.02 below degree 32 (grey band)")
ax[1].legend(fontsize=8)
cr, rl = np.load(S / "centre_relax_optimal_E5_K4000.npz"), np.load(S / "row_linear_opt.npz")
for (lo, hi), col in zip(((1, 2), (4, 8), (16, 32)), ("C1", "C3", "C4")):
    m = (d >= lo) & (d < hi)
    ax[2].plot(ep, [np.median(bn(w["U"][s], w["V"][s])[m]) if s else 0 for s in range(len(ep))], "-", color=col, lw=2, label=f"walk, degree {lo}-{hi - 1}")
    ax[2].plot(cr["epoch"][::2], [np.median(bn(U, cr["Vstar"])[m]) for U in cr["U"][::2]], "--", color=col, label="contexts = optimum (exact)")
    ax[2].plot(ep[rl["snaps"]], [np.median(bn(U, rl["V"])[m]) for U in rl["U"]], ":", color=col, lw=2, label="closed-form linear row")
ax[2].axhline(1, color="k", lw=0.7), ax[2].axvspan(0, 2.5, color="0.93", zorder=0)
ax[2].set(xlabel="epoch", ylabel="norm / optimal norm",
          title="(c) Training-free versions: optimal contexts make mid degrees too fast;\nlinearizing each row makes rare nodes too slow (grey = train window)")
ax[2].legend(fontsize=7, ncol=3)
lam = np.load(S / "row_linear_e0.5.npz")["lam"]
ax[3].plot(bd, med(lam[:, 0]), "o-", label="smallest"), ax[3].plot(bd, med(lam[:, -1]), "o-", label="largest")
ax[3].set(xscale="log", yscale="log", xlabel="degree", ylabel="eigenvalue of row curvature (per unit of summed step)",
          title="(d) Each node's own problem: curvature at its target rises with degree;\nrare nodes' rows are nearly flat (smallest ~0.2 at degree 1)")
ax[3].legend()
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(S / "hypotheses.png", dpi=125)
