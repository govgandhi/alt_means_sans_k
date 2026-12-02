"""Observed hub ends vs the corpus-share threshold k* = c N (0.025/alpha)^2, c = 0.007 (P-S1,
analysis/ba_turnover_theory.md, "Step 2"). No training: existing Gensim runs, all seeds pooled.

c was read off N = 10^4, 10^5 and the n = 2000 flow comparison at alpha = .025; the alpha = .018 and .0125
panels were predicted before their hub ends were inspected.
Bins: 8 per decade, pooled nodes over seeds, >= 5 nodes; median balanced norm with 95% bootstrap band
(500 resamples); n printed per bin.
Output: results/ba_mechanism/kstar.png
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R = "results/ba_mechanism/runs/"
C = 0.007
PANELS = {
    "graph size (α = .025, E = 5)": [
        ("N = 10⁴", 1e4, 0.025, [f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)]),
        ("N = 3·10⁴", 3e4, 0.025, [R + f"ba_N30000_W10_E5_s{s}.npz" for s in range(5)]),
        ("N = 10⁵", 1e5, 0.025, [R + f"ba_N100000_W10_E5_s{s}.npz" for s in range(5)])],
    "step size (N = 10⁴, E = 5)": [
        ("α = .025", 1e4, 0.025, [f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)]),
        ("α = .018 (predicted)", 1e4, 0.018, [R + f"ba_W10_E5_s{s}_alpha0.018.npz" for s in range(5)]),
        ("α = .0125 (predicted)", 1e4, 0.0125, [R + f"ba_W10_E5_s{s}_alpha0.0125.npz" for s in range(5)])],
}
EDGES = 10 ** np.arange(np.log10(5), np.log10(3000), 1 / 8)
RNG = np.random.default_rng(0)


def pooled(files):
    K, B = [], []
    for f in files:
        d = np.load(ROOT / f, allow_pickle=True)
        K.append((d["x"] if "x" in d else d["degree"]).astype(float))
        B.append(d["balanced_norm"])
    return np.concatenate(K), np.concatenate(B)


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    for ax, (title, rows) in zip(axes, PANELS.items()):
        for (label, N, a, files), color in zip(rows, ("tab:blue", "tab:orange", "tab:green")):
            K, B = pooled(files)
            x, m, lo, hi, n = [], [], [], [], []
            for l, h in zip(EDGES[:-1], EDGES[1:]):
                sel = B[(K >= l) & (K < h)]
                if len(sel) < 5:
                    continue
                boot = [np.median(RNG.choice(sel, len(sel))) for _ in range(500)]
                x.append(np.sqrt(l * h)); m.append(np.median(sel)); n.append(len(sel))
                lo.append(np.percentile(boot, 2.5)); hi.append(np.percentile(boot, 97.5))
            ax.fill_between(x, lo, hi, color=color, alpha=0.2, linewidth=0)
            ax.plot(x, m, "o-", ms=3, color=color, label=label)
            for xi, mi, ni in zip(x, m, n):
                if xi > 20:
                    ax.annotate(str(ni), (xi, mi), textcoords="offset points", xytext=(0, 6), fontsize=6, color=color, ha="center")
            ks = C * N * (0.025 / a) ** 2
            ax.axvline(ks, color=color, ls="--", lw=1.2)
            ax.text(ks, 0.02, f" k*={ks:.0f}", color=color, fontsize=8, rotation=90, va="bottom",
                    transform=ax.get_xaxis_transform())
        ax.set(xscale="log", xlabel="degree k", ylabel="balanced norm (median, pooled seeds)",
               title=f"{title}: observed curves; dashed = predicted k* = {C}·N·(.025/α)²")
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/kstar.png", dpi=120)


if __name__ == "__main__":
    main()
