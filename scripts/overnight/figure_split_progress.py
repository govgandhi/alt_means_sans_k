"""Post hoc diagnostic (2026-12-04): split each node's progress into the part along its optimal vector and the
part pointing elsewhere, instead of one length fraction (which mixes the two).
  along  = <u_i, u*_i> / |u*_i|^2   (5-seed median, from summary 'par')
  off    = sqrt(r^2 - along^2)        (from the 5-seed medians of r and along; approximate)
x axes: total nudging with negative-sample hits (clock from epoch 0; see figure_clock_negatives.py) and epochs.
BlogCatalog, window {W}; colour = degree bin; the four lines of one colour are the 5/10/15/20-epoch runs.
Output: results/overnight/c0/fig_split_progress.png
Run: python -I scripts/overnight/figure_split_progress.py
"""
import contextlib
import io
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
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
for b in keep:
    k = (z["idx"] == b) & z["live"]
    deg = np.exp(np.log(z["degree"][k]).mean())
    for E in A.EPOCHS:
        t = z[f"E{E}_t"]
        ok = t >= 1
        r, p = z[f"E{E}_r"][:, k].astype(float), z[f"E{E}_par"][:, k].astype(float)
        along = np.median(p, 1)[ok]
        off = np.median(np.sqrt(np.clip(r**2 - p**2, 0, None)), 1)[ok]
        x = np.log(np.median((z[f"E{E}_clock"] * boost[None, :])[:, k], 1)[ok])
        ax[0].plot(x, along, color=cols[b], lw=1.1, label=f"degree ~{deg:.0f}" if E == 20 else None)
        ax[1].plot(x, off, color=cols[b], lw=1.1)
        ax[2].plot(t[ok], off, color=cols[b], lw=1.1)
ax[0].set(title="part along the optimal vector", xlabel="log total nudging (positives + negative hits)",
          ylabel="fraction of optimal length")
ax[1].set(title="part pointing elsewhere", xlabel="log total nudging (positives + negative hits)",
          ylabel="fraction of optimal length")
ax[2].set(title="part pointing elsewhere, against epochs", xlabel="epochs of training", ylabel="fraction of optimal length")
ax[0].axhline(1, color="k", lw=0.6)
for a in ax[1:]:
    a.axhline(0, color="k", lw=0.6)
ax[0].legend(fontsize=6.5, ncol=2, title="colour = degree; 4 lines each = 5/10/15/20 epochs", title_fontsize=7)
fig.suptitle(f"BlogCatalog, window {W}: right length is not right vector (post hoc diagnostic)")
fig.savefig(A.IN / f"c0/fig_split_progress{'' if SETTING == 'defaults' else '_' + SETTING}.png", dpi=150)
