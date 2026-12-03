"""Raw time courses behind the smooth-walk analysis (BlogCatalog, Gensim defaults), for inspection.

Panels per degree group, against epoch: (a) part along the optimal vector, (b) part pointing elsewhere,
(c) balanced norm / optimal norm, each for the smooth walk (solid) and Gensim fresh-walk seed 0 (dashed);
(d) H1 (linearized dynamics at the optimum, from epoch 1) against the smooth walk, train window shaded;
(e) local approach rate k = -d log(1 - par) / d tau of the smooth walk.
Inputs: results/sampled_target/blog/{trajectory.npz, defaults/smooth/report_series.npz,
        defaults/smooth/linear_from_e1.00_M40_C40.npz}
Output: results/sampled_target/blog/defaults/smooth/guts.png
Run: .venv/bin/python -I scripts/sampled_target/guts_figure.py
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLOG = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
S = BLOG / "defaults/smooth"
GROUPS = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 100), (100, 400), (400, 5000)]

z, tr = np.load(S / "report_series.npz"), np.load(BLOG / "trajectory.npz")
lin = np.load(S / "linear_from_e1.00_M40_C40.npz")
d, ep, tau = z["degree"], z["K4000_progress"] * 5, z["K4000_sum_alpha"]
cols = plt.cm.plasma(np.linspace(0.05, 0.85, len(GROUPS)))[::-1]
fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
ax = ax.ravel()
for (lo, hi), c in zip(GROUPS, cols):
    m = (d >= lo) & (d < hi)
    lab = f"deg {lo}-{hi - 1}" if hi < 5000 else f"deg {lo}+"
    for a, key, tkey in ((ax[0], "par", "par"), (ax[1], "perp", "perp"), (ax[2], "ratio", None)):
        a.plot(ep, [np.median(z[f"K4000_{key}"][s][m]) for s in range(len(ep))], "-", color=c, lw=1.8, label=lab)
        g = tr[tkey] if tkey else tr["norm"] / tr["opt_norm"]
        a.plot(ep, [np.median(g[s][m]) for s in range(len(ep))], "--", color=c, lw=1)
    a = ax[3]
    a.plot(ep, [np.median(z["K4000_ratio"][s][m]) for s in range(len(ep))], "-", color=c, lw=1.8)
    a.plot(lin["epoch"], [np.median(r[m]) for r in lin["ratio"]], ":", color=c, lw=2)
    p = np.array([np.median(z["K4000_par"][s][m]) for s in range(len(ep))])
    k = -np.diff(np.log(np.clip(1 - p, 1e-6, None))) / np.diff(tau)
    if hi <= 400:
        ax[4].plot(0.5 * (ep[1:] + ep[:-1]), k, "-", color=c, lw=1.5)
for a, t in zip(ax[:5], ["(a) part along the optimal vector (1 = arrived)", "(b) part pointing elsewhere (÷ optimal norm)",
                          "(c) balanced norm ÷ optimal norm", "(d) H1: linearized at optimum from epoch 1 (dotted) vs smooth walk",
                          "(e) local approach rate of (a), smooth walk"]):
    a.set_title(t, fontsize=10), a.set_xlabel("epoch"), a.grid(alpha=0.3)
for a in (ax[0], ax[2], ax[3]):
    a.axhline(1, color="k", lw=0.7)
ax[3].axvspan(1, 2.5, color="0.85", zorder=0), ax[3].text(1.05, 0.05, "train window scored", fontsize=8, transform=ax[3].get_xaxis_transform())
ax[3].axvspan(2.5, 5, color="0.95", zorder=0), ax[3].text(2.6, 0.05, "held out (not scored yet)", fontsize=8, transform=ax[3].get_xaxis_transform())
ax[4].set_yscale("log"), ax[4].set_ylabel("-d log(1-par) / d(sum of steps)")
ax[0].legend(fontsize=8, ncol=2, title="solid: smooth walk · dashed: Gensim", title_fontsize=8)
ax[5].axis("off")
ax[5].text(0, 1, "What to look for\n\n"
           "(a) rare nodes still climbing at epoch 5; degree 100-399 stalls at 0.95\n"
           "(b) the off-optimum part forms in the first 0.1 epoch, then stays\n"
           "(c) hubs overshoot (to 1.4 by epoch 0.4) and come back\n"
           "(d) H1 misses: too slow at degree 1, too fast at degree 10-40,\n     cannot produce the hub overshoot\n"
           "(e) the rate rises only weakly with degree and falls over time\n     (the step size decays, so the clock slows)\n\n"
           "Gensim (dashed) vs smooth walk (solid): Gensim is slightly ahead at\n"
           "low degree and overshoots far less at hubs; noise damps the hubs.\n\n"
           "(d) shows H1 into the held-out epochs too; only epochs 1-2.5 were scored.", va="top", fontsize=10, family="monospace")
fig.tight_layout()
fig.savefig(S / "guts.png", dpi=130)
