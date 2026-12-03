"""Plateau vs starting learning rate (analysis/ba_turnover_theory.md, "Plateau: SGD-equilibrium").

Plateau = mean absolute balanced norm over nodes with degree 20-30, per seed; N = 10^4,
Gensim defaults A (alpha 0.025: results/step0/runs/ba_A_s*.npz; alpha 0.0125:
results/ba_mechanism/runs/ba_W10_E5_s*_alpha0.0125.npz). Exact optimum 1.313.
Pass rule: E2(alpha/2)/E2(alpha) in [0.60, 0.82], E2 = plateau^2 - 1.313^2.
Also plots the full absolute curve for both alphas. Output: results/ba_mechanism/alpha_plateau.{png,json}
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import t as tdist

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OPT, T = 1.313143156823664, tdist.ppf(0.975, 4)
RUNS = {0.025: [ROOT / f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)],
        0.0125: [ROOT / f"results/ba_mechanism/runs/ba_W10_E5_s{s}_alpha0.0125.npz" for s in range(5)]}


def deg(z):
    return z["x"] if "x" in z.files else z["degree"]


def main() -> None:
    plateau = {a: np.array([np.load(p)["balanced_norm"][(deg(np.load(p)) >= 20) & (deg(np.load(p)) <= 30)].mean()
                            for p in ps]) for a, ps in RUNS.items()}
    E2 = {a: v**2 - OPT**2 for a, v in plateau.items()}
    ratio = E2[0.0125].mean() / E2[0.025].mean()
    ratio_seed = E2[0.0125] / E2[0.025]
    ok = 0.60 <= ratio <= 0.82
    pred = np.sqrt(OPT**2 + 2**-0.5 * E2[0.025].mean())
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for a, c in [(0.025, "tab:blue"), (0.0125, "tab:red")]:
        m, ci = plateau[a].mean(), T * plateau[a].std(ddof=1) / np.sqrt(5)
        ax[0].errorbar(a, m, ci, fmt="o", color=c, capsize=4, ms=7, label=f"α = {a}: {m:.3f} ± {ci:.3f}")
        d = np.concatenate([deg(np.load(p)) for p in RUNS[a]])
        y = np.concatenate([np.load(p)["balanced_norm"] for p in RUNS[a]])
        e = np.unique(np.round(np.logspace(np.log10(5), np.log10(d.max()), 25)))
        k = [(d >= lo) & (d < hi) for lo, hi in zip(e[:-1], e[1:])]
        k = [s for s in k if s.sum() >= 50]
        ax[1].plot([np.exp(np.log(d[s]).mean()) for s in k], [y[s].mean() for s in k], "o-", color=c, ms=3, label=f"α = {a}")
    ax[0].plot(0.0125, pred, "k*", ms=14, label=f"equilibrium prediction {pred:.3f} (band shaded)")
    lo, hi = np.sqrt(OPT**2 + 0.60 * E2[0.025].mean()), np.sqrt(OPT**2 + 0.82 * E2[0.025].mean())
    ax[0].fill_between([0.011, 0.014], lo, hi, color="0.5", alpha=0.25)
    ax[0].axhline(OPT, color="k", ls=":", label=f"exact optimum {OPT:.3f}")
    ax[0].set(xscale="log", xlim=(0.009, 0.035), xlabel="starting learning rate α", ylabel="plateau (abs. balanced norm, degree 20–30)",
              title=f"{'PASS' if ok else 'FAIL'}: excess² ratio {ratio:.3f} (rule 0.60–0.82)")
    ax[0].legend(fontsize=8)
    ax[1].axhline(OPT, color="k", ls=":")
    ax[1].axvspan(20, 30, color="0.85")
    ax[1].set(xscale="log", xlabel="degree", ylabel="absolute balanced norm", title="Whole curve, 5 seeds pooled (grey: plateau window)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/alpha_plateau.png", dpi=130)
    out = {"plateau": {str(a): v.tolist() for a, v in plateau.items()}, "excess2_ratio": float(ratio),
           "excess2_ratio_per_seed": ratio_seed.tolist(), "predicted_plateau": float(pred), "pass": bool(ok)}
    (ROOT / "results/ba_mechanism/alpha_plateau.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
