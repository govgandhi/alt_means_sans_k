"""Absolute (unnormalized) norms across N = 10^4, 3x10^4, 10^5 (W = 10, E = 5, Gensim defaults).

Running median (100-node windows) of balanced and raw center norms, 5 seeds pooled, plus each
size's mean norm (the divisor used in all normalized plots). Descriptive only.
Output: results/ba_mechanism/absolute_norms.{png,json}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unbinned_view import ROOT, running  # noqa: E402


def load(N, key):
    paths = ([ROOT / f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)] if N == 10_000 else
             [ROOT / f"results/ba_mechanism/runs/ba_N{N}_W10_E5_s{s}.npz" for s in range(5)])
    zs = [np.load(p) for p in paths]
    d = np.concatenate([z["x" if N == 10_000 else "degree"] for z in zs])
    y = np.concatenate([z[key] for z in zs])
    return d, y, float(np.mean([z[key].mean() for z in zs]))


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
out = {}
for ax, key in zip(axes, ("balanced_norm", "raw_norm")):
    for N, c in [(10_000, "tab:blue"), (30_000, "tab:green"), (100_000, "tab:orange")]:
        d, y, mean = load(N, key)
        x, q = running(d, y, 100)
        ax.plot(x, q[:, 1], color=c, lw=2, label=f"N = {N:,} (mean norm {mean:.3f})")
        ax.fill_between(x, q[:, 0], q[:, 2], color=c, alpha=0.1)
        out.setdefault(key, {})[str(N)] = {"mean": mean,
            "median_at_deg": {str(k): float(np.median(y[d == k])) for k in (5, 10, 20)},
            "median_deg_40_80": float(np.median(y[(d >= 40) & (d <= 80)])),
            "median_deg_250_500": float(np.median(y[(d >= 250) & (d <= 500)])) if ((d >= 250) & (d <= 500)).sum() else None}
    ax.set(xscale="log", xlabel="degree", ylabel=f"{key.replace('_', ' ')} (absolute)", title=f"{key.replace('_', ' ')}, not normalized")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "results/ba_mechanism/absolute_norms.png", dpi=130)
(ROOT / "results/ba_mechanism/absolute_norms.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
