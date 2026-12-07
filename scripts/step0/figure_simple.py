"""Norm vs degree on the simple random graphs (simple_corpus.py + train.py GRAPH COLUMN SEED).

One panel per norm (raw, balanced), the three settings overlaid; each norm is divided by its
run mean so the settings share an axis. Per seed, nodes are averaged by integer degree (k-regular:
by token count in bins of 20, since every degree is equal); points are the mean over seeds,
error bars s.e. over seeds; a bin is kept only if it has >= 10 nodes in every seed.
Run: python scripts/step0/figure_simple.py er|regular   -> results/step0/GRAPH/GRAPH_norms.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

graph = sys.argv[1]
D = Path(__file__).resolve().parents[2] / "results/step0" / graph
LABEL = {"A": "Gensim defaults", "B": "PNAS (Murray et al.)", "SW": "Schakel & Wilson"}
COLOR = {"A": "tab:blue", "B": "tab:red", "SW": "tab:green"}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
for c in LABEL:
    runs = [np.load(f) for f in sorted(D.glob(f"{graph}_{c}_s*.npz"))]
    xs = [r["counts"] // 20 * 20 + 10 if graph == "regular" else r["x"] for r in runs]
    bins = sorted(set.intersection(*[{b for b in np.unique(x) if (x == b).sum() >= 10} for x in xs]))
    for i, key in enumerate(["raw_norm", "balanced_norm"]):
        m = np.array([[(r[key] / r[key].mean())[x == b].mean() for b in bins] for r, x in zip(runs, xs)])
        ax[i].errorbar(bins, m.mean(0), m.std(0, ddof=1) / np.sqrt(len(runs)), fmt="o-", ms=4, color=COLOR[c],
                       label=f"{LABEL[c]} (mean {np.mean([r[key].mean() for r in runs]):.2f})")
        if i == 0:
            print(c, "bins", bins[0], "-", bins[-1], " raw/mean per bin:", np.round(m.mean(0), 3).tolist())
xl = "token count (every degree = 10)" if graph == "regular" else "degree"
for i, t in enumerate(["raw norm / run mean", "balanced norm / run mean"]):
    ax[i].axhline(1, color="black", lw=0.6)
    ax[i].set(xlabel=xl, ylabel=t, title=t)
    ax[i].legend(fontsize=8)
name = {"regular": "Random 10-regular graph", "er": "Erdos-Renyi graph, mean degree 10"}[graph]
fig.suptitle(f"{name}, N = 3000, 10 walks x 80 per node, 5 seeds")
fig.tight_layout()
fig.savefig(D / f"{graph}_norms.png", dpi=120)
