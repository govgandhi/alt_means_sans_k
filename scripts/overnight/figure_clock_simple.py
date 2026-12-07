"""Readable version of Fig. B (post hoc clock: counted from epoch 0, judged from epoch 1), BlogCatalog window 5.
Left: fraction of optimal length reached against training time (epochs); right: the same against total nudging.
Colour = degree bin (light = rare, dark = hubs); the four lines of one colour are the 5/10/15/20-epoch runs.
Input: results/overnight/blog/defaults/reduced.npz. Output: results/overnight/c0/fig_clock_simple.png
Run: python -I scripts/overnight/figure_clock_simple.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_c0  # noqa: E402,F401  (sets the epoch-0 clock in analyze.load)
import analyze as A  # noqa: E402

plt = A.plt
z = A.load("blog", "defaults")
keep = z["keep"][::2]
cols = dict(zip(keep, plt.cm.Blues(np.linspace(0.3, 1.0, len(keep)))))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
for b in keep:
    m = (z["idx"] == b) & z["live"]
    deg = np.exp(np.log(z["degree"][m]).mean())
    for E in A.EPOCHS:
        t, r, c = z[f"E{E}_t"], np.median(z[f"E{E}_r"][:, m], 1), np.median(z[f"E{E}_clock"][:, m], 1)
        ok = t >= 1
        lab = f"degree ~{deg:.0f}" if E == 20 else None
        ax[0].plot(t[ok], r[ok], color=cols[b], lw=1.2, label=lab)
        ax[1].plot(np.log(c[ok]), r[ok], color=cols[b], lw=1.2)
ax[0].set(xlabel="epochs of training", ylabel="fraction of optimal length reached",
          title="against time: the 4 runs of one degree split apart")
ax[1].set(xlabel="log total nudging (step size x pairs, from epoch 0)", ylabel="fraction of optimal length reached",
          title="against nudging: the 4 runs of one degree merge,\nbut each degree is its own copy of the S-curve")
for a in ax:
    a.axhline(1, color="k", lw=0.6)
ax[0].legend(fontsize=7, title="colour = degree bin\n4 lines each = 5/10/15/20 epochs", title_fontsize=7)
fig.suptitle("BlogCatalog, window 5 (5-seed medians; points before epoch 1 not shown)")
fig.savefig(A.IN / "c0/fig_clock_simple.png", dpi=150)
