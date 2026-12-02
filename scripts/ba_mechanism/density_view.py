"""Conditional density p(norm | degree), descriptive only.

2-D histogram of (log10 degree, normalized balanced norm), every node from 5 seeds, each
degree column (0.05 decade wide) normalized to its own maximum. Columns with fewer than
15 nodes are greyed out. Running median from unbinned_view.py is overlaid.
One panel each for N = 10^4 and 10^5. Output: results/ba_mechanism/density_view.png
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unbinned_view import ROOT, nodes, running  # noqa: E402

xe = np.arange(np.log10(5) - 0.025, np.log10(1700) + 0.05, 0.05)
ye = np.linspace(0.85, 1.25, 81)
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, N in zip(axes, (10_000, 100_000)):
    d, y = nodes(N)
    H, _, _ = np.histogram2d(np.log10(d), np.clip(y, ye[0], ye[-1] - 1e-9), bins=[xe, ye])
    counts = H.sum(1)
    Hn = np.where(counts[:, None] >= 15, H / np.maximum(H.max(1, keepdims=True), 1), np.nan)
    ax.set_facecolor("0.9")
    im = ax.pcolormesh(10**xe, ye, Hn.T, cmap="magma_r", vmin=0, vmax=1, shading="flat")
    x, q = running(d, y, window=100)
    ax.plot(x, q[:, 1], color="tab:cyan", lw=2, label="running median (100-node windows)")
    ax.set(xscale="log", xlabel="degree", title=f"N = {N:,}")
    ax.legend(fontsize=8, loc="lower right")
axes[0].set_ylabel("balanced norm / mean")
fig.suptitle("p(norm | degree): each degree column scaled to its own max; 5 seeds, every node")
fig.colorbar(im, ax=axes, label="density relative to column max (grey: < 15 nodes)", shrink=0.85)
fig.savefig(ROOT / "results/ba_mechanism/density_view.png", dpi=130, bbox_inches="tight")
