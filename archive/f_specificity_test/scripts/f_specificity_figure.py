"""Figures for the F specificity test (analysis/f_specificity_spec.md): the data behind the pooled estimate.

Rows: 5 epochs, 20 epochs. Low-degree class of F, small (more specific) vs large communities.
 (a) optimal and trained balanced norm vs exact degree, per community size (mean over nodes; trained = 5-seed mean)
 (b) absolute shortfall (optimal - trained) vs degree, per community size, mean +/- s.e. over nodes
 (c) per-degree difference small - large with 95% intervals; pooled estimate and the +/-0.02 band
 (d) every node: absolute shortfall vs specificity KL_q, coloured by community size, for the three most
     populated degrees (side by side)
Inputs:  results/sampled_target/factorial/F/{nodes.npz, specificity_test.json, defaults/spec.npz,
         defaults/runs/E{E}_s{seed}/summary.npz}
Output:  results/sampled_target/factorial/F/specificity_test.png
Run:     python -I scripts/factorial/f_specificity_figure.py   (after f_specificity.py)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "results/sampled_target/factorial/F"
SMALL, LARGE = "#2a78d6", "#eb6834"


def main() -> None:
    nodes = np.load(F / "nodes.npz")
    kl = np.load(F / "defaults/spec.npz")["kl_q"]
    test = json.loads((F / "specificity_test.json").read_text())
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25})
    fig = plt.figure(figsize=(13, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    for row, E in enumerate((5, 20)):
        runs = [np.load(F / "defaults/runs" / f"E{E}_s{s}" / "summary.npz") for s in range(5)]
        opt, deg = runs[0]["opt_length"], runs[0]["degree"].astype(int)
        trained = np.mean([opt * z["length"][-1] for z in runs], 0)
        a = opt - trained
        low = ~nodes["high"] & (opt > 0)
        degs = [p["degree"] for p in test[f"E{E}"]["per_degree"]]
        ax = [fig.add_subplot(gs[row, i]) for i in range(3)]
        for lab, grp, col in (("small communities", nodes["small"], SMALL), ("large communities", ~nodes["small"], LARGE)):
            ms = [low & grp & (deg == d) for d in degs]
            ax[0].plot(degs, [opt[m].mean() for m in ms], "--", color=col, lw=1.2, label=f"optimum, {lab}")
            ax[0].plot(degs, [trained[m].mean() for m in ms], "o-", color=col, ms=3, lw=1.2, label=f"trained, {lab}")
            ax[1].errorbar(degs, [a[m].mean() for m in ms], yerr=[a[m].std(ddof=1) / np.sqrt(m.sum()) for m in ms],
                           fmt="o-", color=col, ms=3, lw=1.2, capsize=2, label=lab)
        ax[0].set(xlabel="degree", ylabel="balanced norm", title=f"{E} epochs: optimum and trained")
        ax[1].set(xlabel="degree", ylabel="absolute shortfall", title="shortfall (mean ± s.e. over nodes)")
        per = test[f"E{E}"]["per_degree"]
        ax[2].errorbar(degs, [p["diff"] for p in per], yerr=[1.96 * p["se"] for p in per], fmt="o", color="k", ms=3, capsize=2)
        est, (lo, hi) = test[f"E{E}"]["pooled_diff"], test[f"E{E}"]["ci95"]
        ax[2].axhspan(lo, hi, color="0.6", alpha=0.4, label=f"pooled {est:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        ax[2].axhspan(-0.02, 0.02, color="0.9", zorder=0, label="±0.02 band")
        ax[2].axhline(0, color="k", lw=0.6)
        ax[2].set(xlabel="degree", ylabel="small − large", title=test[f"E{E}"]["reading"])
        if row == 0:
            ax[0].legend(fontsize=6, frameon=False)
            ax[1].legend(fontsize=6, frameon=False)
        ax[2].legend(fontsize=6, frameon=False)
        top = sorted(per, key=lambda p: -(p["n_small"] + p["n_large"]))[:3]
        for i, p in enumerate(sorted(top, key=lambda p: p["degree"])):
            axs = fig.add_subplot(gs[row, 3 + i])
            for grp, col in ((nodes["small"], SMALL), (~nodes["small"], LARGE)):
                m = low & grp & (deg == p["degree"])
                axs.scatter(kl[m], a[m], s=4, alpha=0.5, color=col, lw=0)
            axs.set(xlabel="specificity KL_q", ylabel="absolute shortfall", title=f"degree {p['degree']}, every node")
    fig.savefig(F / "specificity_test.png", dpi=200)


if __name__ == "__main__":
    main()
