"""Plot 1 of the link-prediction pilot: trained (Gensim defaults) vs optimal balanced norm against degree.

Inputs: results/linkpred_pilot/NAME/normal_s0.npz (gensim_pilot.py) and
results/linkpred_pilot/NAME/defaults/opt_s{0,1}.npz (run_optimum.sh; balanced factors, so row norms of U are
balanced norms). Output: results/linkpred_pilot/NAME/compare.png and compare.json (bin medians, node counts,
trained/optimal ratio per bin, largest disagreement between the two optimum starts).
Bins: log-spaced, 4 per decade, >= 10 nodes; medians per bin, band = quartiles of the trained norms.
Run: python scripts/linkpred_pilot/plot_compare.py NAME
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main(name: str) -> None:
    base = ROOT / f"results/linkpred_pilot/{name}"
    t = np.load(base / "normal_s0.npz")
    k, kept = t["degree"], t["kept"]
    opts = [np.linalg.norm(np.load(f)["U"], axis=1) for f in sorted((base / "defaults").glob("opt_s*.npz"))]
    edges = 10 ** np.arange(np.floor(np.log10(k[kept].min()) * 4) / 4, np.log10(k.max()) + 0.25, 0.25)
    idx = np.where(kept, np.digitize(k, edges), -1)
    bins = [b for b in np.unique(idx[kept]) if (idx == b).sum() >= 10]
    x = np.array([np.exp(np.log(k[idx == b]).mean()) for b in bins])
    cnt = [int((idx == b).sum()) for b in bins]
    tq = np.array([np.percentile(t["norm_balanced"][idx == b], [25, 50, 75]) for b in bins])
    om = np.array([[np.median(o[idx == b]) for b in bins] for o in opts])
    start_gap = float(np.abs(om / om[0] - 1).max()) if len(opts) > 1 else None

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(x, tq[:, 0], tq[:, 2], alpha=0.2, color="C0")
    ax.plot(x, tq[:, 1], "o-", color="C0", label="Gensim defaults (seed 0; band: quartiles)")
    ax.plot(x, om[0], "s-", color="k", label=f"optimum ({len(opts)} start{'s' if len(opts) > 1 else ''})")
    for row in om[1:]:
        ax.plot(x, row, "s--", color="0.4", ms=3)
    for xi, c in zip(x, cnt):
        ax.annotate(str(c), (xi, 0), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=6, color="0.3")
    ax.set_xscale("log")
    ax.set_xlabel("degree")
    ax.set_ylabel("norm (balanced gauge), bin median")
    ax.set_title(f"{name}  (n = {int(t['nodes'])}, m = {int(t['edges'])})", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(base / "compare.png", dpi=150)
    json.dump(dict(degree=x.tolist(), nodes=cnt, trained_median=tq[:, 1].tolist(), optimum_median=om.tolist(),
                   ratio_trained_over_optimum=(tq[:, 1] / om[0]).tolist(), optimum_start_gap=start_gap),
              open(base / "compare.json", "w"), indent=1)
    print(name, "ratio trained/optimum per bin:", np.round(tq[:, 1] / om[0], 3).tolist(), "start gap", start_gap)


if __name__ == "__main__":
    main(sys.argv[1])
