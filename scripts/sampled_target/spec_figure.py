"""Per-node figure for spec_check.py (no binning except panel d's degree groups).

(a) optimal norm vs degree, every node, coloured by specificity KL_q
(b) optimal norm vs specificity, every node, coloured by degree
(c) what degree adds once specificity is known: residual of optimal norm after a smooth fit on KL_q, vs degree
(d) within each degree group (exact degree where >= 30 nodes), rank correlation of optimal norm with KL_q
Inputs: results/sampled_target/blog/defaults/{spec_check.npz, spec_check.json}
Output: results/sampled_target/blog/defaults/spec_check.png
Run: .venv/bin/python -I scripts/sampled_target/spec_figure.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

O = Path(__file__).resolve().parents[2] / "results/sampled_target/blog/defaults"
z, r = np.load(O / "spec_check.npz"), json.loads((O / "spec_check.json").read_text())
norm, deg, kq = z["norm"], z["degree"], z["kl_q"]
rng = np.random.default_rng(0)
jit = deg * np.exp(rng.uniform(-0.12, 0.12, len(deg)))  # spread same-degree nodes sideways so each is visible
fig, ax = plt.subplots(2, 2, figsize=(13, 10.5))
ax = ax.ravel()
sc = ax[0].scatter(jit, norm, c=kq, s=4, cmap="viridis", alpha=0.7)
fig.colorbar(sc, ax=ax[0], label="specificity KL (nats)")
ax[0].set(xscale="log", xlabel="degree (each dot one node, nudged sideways)", ylabel="optimal norm",
          title="(a) At any one degree, optimal norms spread widely,\nand the colour (specificity) sorts them")
sc = ax[1].scatter(kq, norm, c=deg, s=4, cmap="plasma", norm=LogNorm(), alpha=0.7)
fig.colorbar(sc, ax=ax[1], label="degree")
ax[1].set(xlabel="specificity KL of the node's contexts (nats)", ylabel="optimal norm",
          title=f"(b) Optimal norm follows specificity across all 10,312 nodes\n(rank correlation {r['reported']['spearman_norm_klq_all']:.2f})")
coef = np.polyfit(kq, norm, 3)
resid = norm - np.polyval(coef, kq)
ax[1].plot(np.sort(kq), np.polyval(coef, np.sort(kq)), "k-", lw=1.2, label="smooth fit used in (c)")
ax[1].legend(fontsize=8)
ax[2].scatter(jit, resid, s=4, c="0.35", alpha=0.5)
e = 10 ** np.linspace(0, np.log10(deg.max()), 25)
mid = [np.median(resid[(deg >= a) & (deg < b)]) if ((deg >= a) & (deg < b)).sum() >= 10 else np.nan for a, b in zip(e[:-1], e[1:])]
ax[2].plot(np.sqrt(e[:-1] * e[1:]), mid, "r-", lw=2, label="running median")
ax[2].axhline(0, color="k", lw=0.7)
ax[2].set(xscale="log", xlabel="degree", ylabel="optimal norm minus what specificity predicts",
          title=f"(c) Degree still adds something: at equal specificity, higher-degree\nnodes have larger optimal norms (partial rank corr. {r['P2']['partial_norm_logdeg_given_klq']:.2f}; rule: |.| <= 0.2)")
ax[2].legend(fontsize=8)
g = r["groups"]
x = [q["median_degree"] for q in g]
y = [q["spearman_norm_klq"] for q in g]
ax[3].scatter(x, y, s=[max(8, q["n"] / 6) for q in g], c=["C3" if v < 0.7 else "C0" for v in y])
ax[3].axhline(0.7, color="k", ls="--", lw=1, label="pass threshold 0.7")
ax[3].set(xscale="log", ylim=(0, 1), xlabel="degree (dot size = number of nodes)", ylabel="rank corr(optimal norm, specificity)",
          title=f"(d) Holding degree fixed, specificity predicts the norm in every group\n(0.67-0.92; one of {len(g)} groups, degree 58 with 37 nodes, is below 0.7)")
ax[3].legend(fontsize=8)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(O / "spec_check.png", dpi=125)
