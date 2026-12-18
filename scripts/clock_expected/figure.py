"""Figure for the equal-clock test (analysis/clock_expected_protocol.md).

(a) trained / optimal balanced norm against degree, runs A-E; (b) the same against clock tau1 (A at tau, B, C, D at 2 tau);
(c) against tau2. Bins: 4 log bins per decade, >= 30 nodes; points = bin medians. Curves on top of each other in (b) or
(c) mean that clock orders the runs. Dashed line: the optimum (ratio 1).
Input: results/clock_expected/{A..E}.npz, {A..E}_vectors.npz. Output: results/clock_expected/clock_test.{png,pdf}
Run: .venv/bin/python -I scripts/clock_expected/figure.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/paper_figs"), str(ROOT / "scripts/clock_expected")]
import matplotlib.pyplot as plt  # noqa: E402
from score import IN, RUNS, binned_log, tables  # noqa: E402
from style import NETWORK_COLORS, NETWORK_MARKERS, OPTIMUM, PAGE, panel, setup  # noqa: E402


def main() -> None:
    setup()
    TA = tables(10)
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.5), constrained_layout=True, sharey=True)
    clocks = {"tau1": lambda p, q: p, "tau2": lambda p, q: 2 * p + 5 * q}
    for (r, lab), c, m in zip(RUNS.items(), NETWORK_COLORS, NETWORK_MARKERS):
        d = np.load(IN / f"{r}.npz")
        ids = np.load(IN / f"{r}_vectors.npz")["ids"]
        ratio = d["trained"] / float(d["optimal"])
        k = d["degree"].astype(float)
        e = 10 ** np.arange(0, np.ceil(np.log10(k.max()) * 4) / 4 + 0.25, 0.25)
        x, y = binned_log(k, ratio, e)
        axes[0].plot(np.exp(x), y, "-", color=c, marker=m, ms=2.8, lw=1.1, label=f"{r}: {lab}")
        if r == "E":
            continue  # E changes the optimum and the gradient, not only the clock; scored separately (R2)
        sel = np.array([int(i) in TA for i in ids])
        for ax, f in zip(axes[1:], clocks.values()):
            t = np.array([f(*TA[int(i)]) for i in ids[sel]]) * (1 if r == "A" else 2)
            et = 10 ** np.arange(np.floor(np.log10(t.min()) * 4) / 4, np.ceil(np.log10(t.max()) * 4) / 4 + 0.25, 0.25)
            x, y = binned_log(t, ratio[sel], et)
            ax.plot(np.exp(x), y, "-", color=c, marker=m, ms=2.8, lw=1.1)
    for ax, title, xl in zip(axes, ("Ratio vs degree", r"vs clock $\tau^{(1)}$ (centre updates)",
                                    r"vs clock $\tau^{(2)}$ (+ context and negative hits)"),
                             ("node degree", r"$\tau^{(1)}$ (relative)", r"$\tau^{(2)}$ (relative)")):
        ax.axhline(1, color=OPTIMUM, lw=1.0, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        panel(ax, "abc"[list(axes).index(ax)], title)
    axes[0].set_ylabel("trained / optimal balanced norm")
    axes[0].legend(fontsize=5.8, handlelength=1.6, loc="upper left")
    fig.savefig(IN / "clock_test.png", dpi=300)
    fig.savefig(IN / "clock_test.pdf")
    print("saved", IN / "clock_test.png")


if __name__ == "__main__":
    main()
