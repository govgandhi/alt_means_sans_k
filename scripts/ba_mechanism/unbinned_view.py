"""Unbinned view of the norm-degree relation (no bin edges; descriptive only).

Every node from 5 seeds, for N = 10^4 (results/step0/runs/ba_A_s*.npz) and N = 10^5 (pilot).
Running median and 10-90% band over windows of equal node count (rank windows in degree),
plus the degree CCDF and each graph's largest degree. Output: results/ba_mechanism/unbinned_view.png
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def nodes(N):
    deg, y = [], []
    for s in range(5):
        if N == 10_000:
            z = np.load(ROOT / f"results/step0/runs/ba_A_s{s}.npz")
            d = z["x"]
        else:
            z = np.load(ROOT / f"results/ba_mechanism/runs/ba_N{N}_W10_E5_s{s}.npz")
            d = z["degree"]
        deg.append(d)
        y.append(z["balanced_norm"] / z["balanced_norm"].mean())
    return np.concatenate(deg), np.concatenate(y)


def running(d, y, window):
    o = np.argsort(d, kind="stable")
    d, y = d[o], y[o]
    step = max(1, window // 4)
    idx = range(0, len(d) - window + 1, step)
    x = np.array([np.exp(np.log(d[i:i + window]).mean()) for i in idx])
    q = np.array([np.percentile(y[i:i + window], [10, 50, 90]) for i in idx])
    return x, q


fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
rng = np.random.default_rng(0)
for N, c in [(10_000, "tab:blue"), (100_000, "tab:orange")]:
    d, y = nodes(N)
    show = rng.random(len(d)) < min(1.0, 20_000 / len(d))
    show |= d > 100
    ax.scatter(d[show], y[show], s=2, color=c, alpha=0.15, rasterized=True)
    x, q = running(d, y, window=100)
    ax.plot(x, q[:, 1], color=c, lw=2, label=f"N = {N:,}: running median (100-node windows)")
    ax.fill_between(x, q[:, 0], q[:, 2], color=c, alpha=0.2)
    ks = np.sort(d)
    ax2.loglog(ks, 1 - np.arange(len(ks)) / len(ks), color=c, label=f"N = {N:,}: max degree {d.max():.0f} ({d.max() / N:.1%} of N)")
ax.set(xscale="log", ylabel="balanced norm / mean", title="Every node, 5 seeds (dots); median and 10–90% band over equal-count windows")
ax.legend(fontsize=8)
ax2.set(xlabel="degree", ylabel="fraction of nodes ≥ degree")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "results/ba_mechanism/unbinned_view.png", dpi=130)
