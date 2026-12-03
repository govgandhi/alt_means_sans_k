"""Plot the d = 100 optimum of the expected loss on the sampled BA graph, with its uncertainty.

Inputs: results/sampled_target/step1/N{N}/opt_s{0,1}.npz, setup.npz (from step1.py).
Outputs: optimum.png, optimum_stats.json in the same folder.
Uncertainty shown: per degree bin, the median with a 95% bootstrap interval (2,000 resamples of
the nodes in the bin, seed 0), the interquartile range of nodes, and the difference between the
two solver starts. Trend: Spearman correlation of norm with degree over all nodes.
Run: .venv-toy/bin/python -I scripts/sampled_target/plot_optimum.py [N]
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.argv = [sys.argv[0], "eval", sys.argv[1] if len(sys.argv) > 1 else "10000"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1 as s  # noqa: E402

deg = np.load(s.OUT / "setup.npz")["degree"]
runs = [np.load(s.OUT / f"opt_s{k}.npz", allow_pickle=True) for k in (0, 1)]
norms = [s.balanced(z["U"], z["V"]) for z in runs]
losses = [float(z["hist"][-1][1]) for z in runs]
rng = np.random.default_rng(0)
rows = []
for lo, hi in s.bins_of(deg):
    m = (deg >= lo) & (deg < hi)
    v = norms[0][m]
    boot = np.median(rng.choice(v, (2000, len(v))), axis=1)
    rows.append(dict(bin=f"[{lo}, {hi if hi < 10**9 else 'max'})", nodes=int(m.sum()),
                     degree_median=float(np.median(deg[m])), median_s0=float(np.median(v)),
                     ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     iqr=[float(np.percentile(v, 25)), float(np.percentile(v, 75))],
                     median_s1=float(np.median(norms[1][m])),
                     start_diff_pct=float(100 * (np.median(v) / np.median(norms[1][m]) - 1))))
rel = norms[0] / norms[1] - 1
rho, p = spearmanr(deg, norms[0])
stats = dict(N=s.N, d=s.D, final_loss=losses, loss_rel_diff=float(abs(losses[0] - losses[1]) / losses[0]),
             per_node_start_diff=dict(median_abs_pct=float(100 * np.median(np.abs(rel))),
                                      p99_abs_pct=float(100 * np.percentile(np.abs(rel), 99)),
                                      max_abs_pct=float(100 * np.abs(rel).max())),
             spearman_norm_degree=dict(rho=float(rho), p=float(p), nodes=int(len(deg))), bins=rows)
(s.OUT / "optimum_stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))

fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
ax[0].scatter(deg, norms[0], s=2, alpha=0.15, color="0.5", label="each node (start 0)")
x = [r["degree_median"] for r in rows]
ax[0].fill_between(x, [r["iqr"][0] for r in rows], [r["iqr"][1] for r in rows], color="tab:green", alpha=0.2,
                   label="middle 50% of nodes in bin")
ax[0].errorbar(x, [r["median_s0"] for r in rows],
               yerr=[[r["median_s0"] - r["ci95"][0] for r in rows], [r["ci95"][1] - r["median_s0"] for r in rows]],
               fmt="o-", color="black", capsize=4, lw=2, label="bin median, 95% interval (start 0)")
ax[0].plot(x, [r["median_s1"] for r in rows], "s--", color="tab:purple", ms=5, label="bin median, start 1")
ax[0].set(xscale="log", xlabel="Degree", ylabel="Optimal norm (balanced gauge)",
          title=f"Optimum, N = {s.N:,}, d = {s.D}: Spearman ρ = {rho:.3f} (p = {p:.0e})")
ax[0].legend(fontsize=8, markerscale=3)
lo, hi = min(map(np.min, norms)), max(map(np.max, norms))
ax[1].scatter(norms[0], norms[1], s=2, alpha=0.25, color="black")
ax[1].plot([lo, hi], [lo, hi], color="tab:orange", lw=1, label="y = x")
ax[1].set(xlabel="Optimal norm, start 0", ylabel="Optimal norm, start 1",
          title=f"Two starts: losses differ by {stats['loss_rel_diff']:.1e} (relative)")
ax[1].legend()
ax[2].hist(100 * rel, bins=120, color="0.4")
ax[2].set(xlabel="Per-node difference between starts (%)", ylabel="Nodes",
          title=f"Median |diff| {stats['per_node_start_diff']['median_abs_pct']:.2f}%, "
                f"99th pct {stats['per_node_start_diff']['p99_abs_pct']:.2f}%, max {stats['per_node_start_diff']['max_abs_pct']:.2f}%")
fig.tight_layout()
fig.savefig(s.OUT / "optimum.png", dpi=140)
