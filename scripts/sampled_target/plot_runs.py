"""Per-node view of step 1: every node of every run, binned as in Fig. 1, for both settings.

Rows: settings (stage0, defaults). Columns: optimum (2 solver starts), Gensim fresh walks,
Gensim one corpus reused (balanced), the same runs' raw norms (what Fig. 1(a)-(c) plot), and all
curves divided by their run's mean norm (Fig. 1(a)-(c)'s y-axis).
Density: node counts on a log-degree x norm grid (first run of each set; all runs look alike).
Curves: one thin line per run (5 Gensim seeds, 2 solver starts) = mean norm in bins of 4 per
decade of degree (Fig. 1's binning), plotted at the bin's mean log degree; bins with < 10 nodes
dropped. The black dashed line in every panel is the optimum (start 0) for reference.
Inputs: results/sampled_target/step1/[defaults/]N10000/{opt,fresh,ordinary}_s*.npz, setup.npz.
Output: results/sampled_target/step1/runs_per_node.png
Run (where the .npz files are): .venv-toy/bin/python -I scripts/sampled_target/plot_runs.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "results/sampled_target/step1"
DIRS = {"stage0": B / "N10000", "defaults": B / "defaults/N10000"}
COLS = [("opt", "balanced", "Optimum (expected loss)"), ("fresh", "balanced", "Gensim, fresh walks"),
        ("ordinary", "balanced", "Gensim, one corpus reused"), ("ordinary", "raw", "Same runs, raw norms"),
        (None, "relative", "Raw norm / run mean (Fig. 1 y-axis)")]


def balanced(U, V):
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def curve(deg, y):
    e = 10 ** np.arange(np.floor(np.log10(deg.min()) * 4) / 4, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, e)
    keep = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
    return (np.array([np.exp(np.log(deg[idx == b]).mean()) for b in keep]),
            np.array([y[idx == b].mean() for b in keep]))


fig, axes = plt.subplots(2, 5, figsize=(24, 9))
for row, (setting, d) in enumerate(DIRS.items()):
    deg = np.load(d / "setup.npz")["degree"]
    runs = {}
    for kind in ("opt", "fresh", "ordinary"):
        runs[kind] = []
        for f in sorted(d.glob(f"{kind}_s*.npz")):
            z = np.load(f, allow_pickle=True)
            runs[kind].append(dict(balanced=balanced(z["U"], z["V"]), raw=np.linalg.norm(z["U"], axis=1)))
    ref = curve(deg, runs["opt"][0]["balanced"])
    ys = np.concatenate([r["balanced"] for k in runs for r in runs[k]] + [r["raw"] for r in runs["ordinary"]])
    ylo, yhi = ys.min() - 0.02, ys.max() + 0.02
    for col, (kind, field, title) in enumerate(COLS):
        ax = axes[row, col]
        if kind is None:
            for k, c, f in (("opt", "black", "balanced"), ("fresh", "tab:blue", "raw"), ("ordinary", "tab:red", "raw")):
                for i, r in enumerate(runs[k]):
                    x, m = curve(deg, r[f] / r[f].mean())
                    ax.plot(x, m, "-", color=c, lw=1, alpha=0.8,
                            label=(f"{k} ({'balanced' if f == 'balanced' else 'raw'})" if i == 0 else None))
            ax.set(ylabel="norm / run mean")
            ax.legend(fontsize=8)
        else:
            first = runs[kind][0][field]
            ax.hexbin(deg, first, xscale="log", gridsize=(45, 40), bins="log", cmap="Greys", mincnt=1,
                      extent=(np.log10(deg.min()), np.log10(deg.max()), ylo, yhi))
            color = {"opt": "black", "fresh": "tab:blue", "ordinary": "tab:red"}[kind]
            for r in runs[kind]:
                x, m = curve(deg, r[field])
                ax.plot(x, m, "-", color=color if field == "balanced" else "tab:orange", lw=1.2, alpha=0.9)
            ax.plot(ref[0], ref[1], "--", color="black", lw=1.2)
            ax.set(ylim=(ylo, yhi), ylabel="norm" if col == 0 else None)
            ax.text(0.97, 0.95, f"{len(runs[kind])} runs", transform=ax.transAxes, ha="right", va="top", fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50, 100, 300], ["5", "10", "20", "50", "100", "300"])
        ax.set_title(f"{setting}: {title}", fontsize=10)
        if row == 1:
            ax.set_xlabel("degree")
fig.suptitle("Sampled BA, N = 10,000: every node (grey density, first run) and every run's binned mean "
             "(thin lines, 4 bins per decade); black dashed = optimum, start 0")
fig.tight_layout()
fig.savefig(B / "runs_per_node.png", dpi=120)
print("wrote", B / "runs_per_node.png")
