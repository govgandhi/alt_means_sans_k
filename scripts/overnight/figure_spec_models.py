"""Figure for spec_models.py: optimal length vs specificity on the rewired trio (exact optima, no training).

Input: results/overnight/spec_models/spec_models.npz (copied from ash). Output: .../fig_spec_models.png
(a) neutral, every node: balanced length vs KL_q, colour = degree
(b) trio, median per degree: balanced length vs median KL_q, one line per wiring (dots = degrees 4..50)
(c) same with the split-free centred score norm
Run: python -I scripts/overnight/figure_spec_models.py
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path(__file__).resolve().parents[2] / "results/overnight/spec_models"
z = np.load(D / "spec_models.npz")
COL = dict(neutral="#1baf7a", assort="#6250d6", disassort="#e87ba4")
R = dict(neutral="-0.03", assort="+0.21", disassort="-0.17")
EDGES = [4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 25, 32, 45, 64, 100]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "font.size": 9, "legend.frameon": False})
fig, ax = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
sc = ax[0].scatter(z["neutral_kl"], z["neutral_balanced"], c=np.log10(z["neutral_degree"]), s=3, cmap="viridis", lw=0)
fig.colorbar(sc, ax=ax[0], label="log10 degree")
ax[0].set(xlabel="specificity KL (nats)", ylabel="optimal length (balanced split)",
          title="(a) neutral wiring, every node\nat equal KL, higher degree sits higher (partial +0.37)")
for a, ms, lab in ((ax[1], "balanced", "optimal length (balanced split)"), (ax[2], "centred", "centred score norm (split-free)")):
    for g in COL:
        d, kl, L = z[f"{g}_degree"], z[f"{g}_kl"], z[f"{g}_{ms}"]
        pts = [(np.median(kl[m]), np.median(L[m])) for lo, hi in zip(EDGES[:-1], EDGES[1:]) if (m := (d >= lo) & (d < hi)).sum() >= 20]
        x, y = np.array(pts).T
        a.plot(x, y, "o-", color=COL[g], ms=4, label=f"{g} (r = {R[g]})")
        a.annotate("degree 4", (x[0], y[0]), fontsize=7, xytext=(4, 0), textcoords="offset points")
    a.set(xlabel="median specificity KL (nats)", ylabel=lab)
    a.legend(fontsize=8)
ax[1].set_title("(b) same degrees, three wirings (median per degree)\none KL-to-length law would overlay the three lines")
ax[2].set_title("(c) split-free measure\nassortative sits far higher at every KL")
fig.suptitle("Optimal length vs specificity on the rewired BA trio (N = 5000, window 5, exact optima)")
fig.savefig(D / "fig_spec_models.png", dpi=150)
