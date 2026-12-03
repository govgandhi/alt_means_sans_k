"""Peak-vs-theory plots (plotting only; rules in analysis/ba_turnover_theory.md).

pilot: peak degree at W·E = 50 for N = 10^4 (Fig. 1(d) runs, results/step0/runs/ba_A_s*.npz)
       and N = 10^5 (pilot), with the written pass band 45-72 shaded. Pass = N = 10^5 inside it.
grid:  peak degree vs W·E (log-log). Theory k_peak = C/(W·E) with C set by the calibration
       cell (10,5) (hollow marker, not a test), shaded ±0.1 decade band; budget cells as
       predictions, split cells as exploratory. Title = PASS/FAIL per the written rule.
Error bars: s.e. over the 5 per-seed whole-curve peaks (peak_fit.py).
Usage: peak_plot.py pilot | peak_plot.py grid BUDGET_CELLS SPLIT_CELLS  (cells as W,E;W,E)
Output: results/ba_mechanism/peak_plot_{pilot,grid}.png
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from peak_fit import RUNS, binned, fit_peak  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BAND = 0.1


def peak(W, E, paths=None):
    x, ys = binned(W, E, paths)
    p, interior, _ = fit_peak(x, ys.mean(0))
    seeds = [fit_peak(x, y)[0] for y in ys]
    return p, float(np.std(seeds, ddof=1) / np.sqrt(len(seeds))), interior


def pilot():
    small = peak(10, 5, [ROOT / f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)])
    big = peak(10, 5)
    lo, hi = 45, 72
    ok = big[2] and lo <= 10 ** big[0] <= hi
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.axhspan(lo, hi, color="tab:green", alpha=0.15, label="pass band 45–72 (written before run)")
    ax.axhline(57, color="tab:green", lw=1, ls=":")
    for xpos, (p, se, inter), lab in [(0, small, "N = 10⁴ (Fig. 1(d), reference)"), (1, big, "N = 10⁵ pilot (test)")]:
        ax.errorbar(xpos, 10**p, yerr=[[10**p - 10**(p - se)], [10**(p + se) - 10**p]], fmt="o", ms=8,
                    mfc="none" if xpos == 0 else None, capsize=4, label=f"{lab}: {10**p:.0f}{'' if inter else ' (edge)'}")
    ax.set(yscale="log", xlim=(-0.6, 1.6), xticks=[0, 1], xticklabels=["N = 10⁴", "N = 10⁵"],
           ylabel="peak degree (whole-curve fit)", title=f"Pilot, W·E = 50: {'PASS' if ok else 'FAIL'}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/peak_plot_pilot.png", dpi=130)
    print({"N1e4": 10 ** small[0], "N1e5": 10 ** big[0], "se_log10_N1e5": big[1], "interior": big[2], "pass": ok})


def grid(budget, split):
    cal = peak(10, 5)
    C = 10 ** cal[0] * 50
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    b = np.geomspace(min(W * E for W, E in budget + [(10, 5)]) / 1.3, max(W * E for W, E in budget) * 1.3, 50)
    ax.plot(b, C / b, "k-", lw=1, label="theory k_peak = C/(W·E)")
    ax.fill_between(b, C / b * 10**-BAND, C / b * 10**BAND, color="0.6", alpha=0.25, label="±0.1 decade")
    ax.errorbar(50, 10 ** cal[0], fmt="o", mfc="none", ms=9, color="k", label="calibration, not a test")
    passes = []
    for W, E in budget:
        p, se, inter = peak(W, E)
        passes.append(inter and abs(p - np.log10(C / (W * E))) <= BAND)
        ax.errorbar(W * E, 10**p, yerr=[[10**p - 10**(p - se)], [10**(p + se) - 10**p]], fmt="o",
                    color="tab:blue", capsize=3, label="prediction (budget)" if len(passes) == 1 else None)
    for i, (W, E) in enumerate(split):
        p, se, _ = peak(W, E)
        ax.errorbar(W * E * (1 + 0.04 * (i + 1)), 10**p, yerr=[[10**p - 10**(p - se)], [10**(p + se) - 10**p]],
                    fmt="s", color="tab:orange", capsize=3, label="split, exploratory" if i == 0 else None)
    ok = all(passes)
    ax.set(xscale="log", yscale="log", xlabel="W·E (walks × epochs)", ylabel="peak degree",
           title=f"N = 10⁵ budget grid: {'PASS' if ok else 'FAIL'} ({sum(passes)}/{len(passes)} in band)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/peak_plot_grid.png", dpi=130)


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        pilot()
    else:
        cells = [[tuple(map(int, c.split(","))) for c in a.split(";") if c] for a in sys.argv[2:4]]
        grid(cells[0], cells[1] if len(cells) > 1 else [])
