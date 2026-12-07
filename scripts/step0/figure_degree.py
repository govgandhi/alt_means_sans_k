"""Degree distribution of the simple-graph corpora (simple_corpus.py), all seeds, vs Poisson(mean).

Run: python scripts/step0/figure_degree.py er|regular   -> results/step0/GRAPH/GRAPH_degree.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[2]
graph = sys.argv[1]
degs = [np.load(f)["strength"].astype(int) for f in sorted((ROOT / "data/derived/step0").glob(f"{graph}_walks_s*.npz"))]
k = np.arange(max(d.max() for d in degs) + 2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, log in zip(ax, [False, True]):
    for s, d in enumerate(degs):
        a.plot(k, np.bincount(d, minlength=len(k)), "o-", ms=3, lw=0.8, alpha=0.7, label=f"seed {s}")
        print(f"seed {s}: n {len(d)}  mean {d.mean():.2f}  var {d.var():.2f}  range {d.min()}-{d.max()}") if not log else None
    a.plot(k, len(degs[0]) * poisson.pmf(k, np.mean(np.concatenate(degs))), "k--", lw=1, label="Poisson(mean)")
    a.axhline(10, color="grey", lw=0.6, ls=":")
    a.set(xlabel="degree", ylabel="number of nodes", yscale="log" if log else "linear",
          title="log scale (dotted: 10 nodes, the figure's bin cutoff)" if log else "linear scale")
ax[0].legend(fontsize=8)
fig.suptitle(f"Degree distribution, {graph} graph (largest component), N = 3000")
fig.tight_layout()
fig.savefig(ROOT / f"results/step0/{graph}/{graph}_degree.png", dpi=120)
