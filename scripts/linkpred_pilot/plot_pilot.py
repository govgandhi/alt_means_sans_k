"""Plot the pilot: balanced norm vs degree for one graph's Gensim-default run (PLAN 5.3, graph screening).

Input: results/linkpred_pilot/NAME/normal_s0.npz (gensim_pilot.py). Output: results/linkpred_pilot/NAME/pilot.png.
Each dot is a node; the line is the median per log-degree bin (4 per decade, >= 10 nodes), the band its
quartiles; node counts per bin are printed under the axis. Nodes dropped by min_count are left out.
Run: python scripts/linkpred_pilot/plot_pilot.py NAME
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main(name: str) -> None:
    d = np.load(ROOT / f"results/linkpred_pilot/{name}/normal_s0.npz")
    k, y = d["degree"][d["kept"]], d["norm_balanced"][d["kept"]]
    edges = 10 ** np.arange(np.floor(np.log10(k.min()) * 4) / 4, np.log10(k.max()) + 0.25, 0.25)
    idx = np.digitize(k, edges)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
    x = np.array([np.exp(np.log(k[idx == b]).mean()) for b in bins])
    q = np.array([np.percentile(y[idx == b], [25, 50, 75]) for b in bins])
    cnt = [int((idx == b).sum()) for b in bins]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(k, y, s=2, alpha=0.15, color="0.5", lw=0, label="nodes")
    ax.fill_between(x, q[:, 0], q[:, 2], alpha=0.25, color="C0")
    ax.plot(x, q[:, 1], "o-", color="C0", label="bin median (band: quartiles)")
    for xi, c in zip(x, cnt):
        ax.annotate(str(c), (xi, 0), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=6, color="0.3")
    ax.set_xscale("log")
    ax.set_xlabel("degree")
    ax.set_ylabel("norm (balanced gauge)")
    ax.set_title(f"{name}: Gensim defaults, seed 0  (n = {int(d['nodes'])}, m = {int(d['edges'])})", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / f"results/linkpred_pilot/{name}/pilot.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
