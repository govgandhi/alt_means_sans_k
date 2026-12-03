"""Observed N-dependence replotted against degree, degree rank N(5/k)^2, and corpus share k/N.

Tests prediction P-N1 (analysis/ba_turnover_theory.md, "Step 1 (paper)"): competition for d-1 dimensions
predicts alignment in rank (k / sqrt(N)); the owner's reading is alignment in k/N. No training.
Data: Gensim defaults E=5 (sample 1e-3), seed means of per-seed bin medians, 8 bins/decade, >=10 nodes per bin
in every seed; bands = min-max over 5 seeds. N=10^4: results/step0/runs/ba_A_s*; 3*10^4, 10^5:
results/ba_mechanism/runs/ba_N*_W10_E5_s*.
Output: results/ba_mechanism/n_collapse.png
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SETS = {10_000: [f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)],
        30_000: [f"results/ba_mechanism/runs/ba_N30000_W10_E5_s{s}.npz" for s in range(5)],
        100_000: [f"results/ba_mechanism/runs/ba_N100000_W10_E5_s{s}.npz" for s in range(5)]}
EDGES = 10 ** np.arange(np.log10(5), np.log10(3000), 1 / 8)
COLORS = {10_000: "tab:blue", 30_000: "tab:orange", 100_000: "tab:green"}


def curve(files):
    runs = []
    for f in files:
        d = np.load(ROOT / f, allow_pickle=True)
        runs.append(((d["x"] if "x" in d else d["degree"]).astype(float), d["balanced_norm"]))
    keep = [(lo, hi) for lo, hi in zip(EDGES[:-1], EDGES[1:]) if all(((k >= lo) & (k < hi)).sum() >= 10 for k, _ in runs)]
    med = np.array([[np.median(b[(k >= lo) & (k < hi)]) for lo, hi in keep] for k, b in runs])
    n = [int(((runs[0][0] >= lo) & (runs[0][0] < hi)).sum()) for lo, hi in keep]
    return np.sqrt([lo * hi for lo, hi in keep]), med.mean(0), med.min(0), med.max(0), n


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for N, files in SETS.items():
        k, mu, lo, hi, n = curve(files)
        for ax, x in zip(axes, (k, N * (5 / k) ** 2, k / N)):
            ax.fill_between(x, lo, hi, color=COLORS[N], alpha=0.2, linewidth=0)
            ax.plot(x, mu, "o-", ms=3, color=COLORS[N], label=f"N = {N:,} (5 seeds)")
        for xi, yi, ni in zip(k, mu, n):
            axes[0].annotate(str(ni), (xi, yi), textcoords="offset points", xytext=(0, -10), fontsize=5, color=COLORS[N], ha="center")
    axes[1].axvline(99, color="0.5", ls=":", label="rank = d − 1 = 99")
    axes[1].invert_xaxis()
    titles = ("against degree k (n per bin, seed 0, under each point)", "against degree rank N(5/k)² (axis reversed)",
              "against corpus share k/N")
    for ax, t in zip(axes, titles):
        ax.set(xscale="log", ylabel="balanced norm (Gensim defaults, E = 5)", title=f"Observed curves {t}")
        ax.legend(fontsize=8)
    axes[0].set_xlabel("degree k")
    axes[1].set_xlabel("rank of degree among N nodes (BA tail)")
    axes[2].set_xlabel("k / N")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/n_collapse.png", dpi=120)


if __name__ == "__main__":
    main()
