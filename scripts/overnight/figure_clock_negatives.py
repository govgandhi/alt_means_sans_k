"""Post hoc diagnostic (2026-12-04, after the frozen test): does counting negative-sample hits make one curve?
Clock from epoch 0, points from epoch 1. Left: positive pairs only (as in fig_clock_simple). Right: each node's
clock multiplied by (1 + negatives landing on it per positive pair), negatives = 5 x q_i x (positive pairs) with
q from Gensim's own table (setup.npz); no fitted numbers. BlogCatalog, window {W}; colour = degree bin.
Output: results/overnight/c0/fig_clock_negatives.png
Run: python -I scripts/overnight/figure_clock_negatives.py
"""
import io
import contextlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
with contextlib.redirect_stdout(io.StringIO()):
    import analyze_c0  # noqa: F401
    import analyze as A

plt = A.plt
SETTING = sys.argv[1] if len(sys.argv) > 1 else "defaults"
W = A.WINDOWS[SETTING]
z = A.load("blog", SETTING)
q = np.load(A.IN / f"blog/{SETTING}/setup.npz")["q"]
m = z["E5_clock"][-1].astype(float)
boost = 1 + 5 * q * m.sum() / 2 / np.where(m > 0, m, np.nan)
keep = z["keep"]
cols = dict(zip(keep, plt.cm.Blues(np.linspace(0.3, 1.0, len(keep)))))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True, sharey=True)
for b in keep:
    k = (z["idx"] == b) & z["live"]
    deg = np.exp(np.log(z["degree"][k]).mean())
    for E in A.EPOCHS:
        t = z[f"E{E}_t"]
        ok = t >= 1
        r = np.median(z[f"E{E}_r"][:, k], 1)[ok]
        for a, f in zip(ax, (1.0, boost[None, :])):
            a.plot(np.log(np.median((z[f"E{E}_clock"] * f)[:, k], 1)[ok]), r, color=cols[b], lw=1.1,
                   label=f"degree ~{deg:.0f}" if (E == 20 and a is ax[0]) else None)
ax[0].set(title="nudging = positive pairs only", xlabel="log total nudging", ylabel="fraction of optimal length reached")
ax[1].set(title="nudging = positive pairs + negative-sample hits", xlabel="log total nudging")
for a in ax:
    a.axhline(1, color="k", lw=0.6)
ax[0].legend(fontsize=7, ncol=2, title="colour = degree; 4 lines each = 5/10/15/20 epochs", title_fontsize=7)
fig.suptitle(f"BlogCatalog, window {W} (post hoc diagnostic, not a frozen test)")
fig.savefig(A.IN / f"c0/fig_clock_negatives{'' if SETTING == 'defaults' else '_' + SETTING}.png", dpi=150)
