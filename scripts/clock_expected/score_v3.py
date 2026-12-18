"""Score v3 of the equal-clock test (analysis/clock_expected_protocol.md, P1, P1', P2) and draw its figure.

Ratio r = trained / optimal balanced norm per node. Clock per node from run A's Gensim tables (score.tables):
tau1 = p, tau2 = 2p + 5q, times each run's factor relative to A (F, G: 4; H: 1). Curves: bins of log tau
(4 per decade, >= 30 nodes); A interpolated in log tau; compared where A's range covers the bin; tolerance 0.05.
Input: results/clock_expected/{A,F,G,H}.npz and *_vectors.npz.
Output: results/clock_expected/verdict_v3.json, clock_test_v3.png
Run: .venv/bin/python -I scripts/clock_expected/score_v3.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/paper_figs"), str(ROOT / "scripts/clock_expected")]
import matplotlib.pyplot as plt  # noqa: E402
from score import IN, binned_log, tables  # noqa: E402
from style import NETWORK_COLORS, NETWORK_MARKERS, OPTIMUM, PAGE, panel, setup  # noqa: E402

TOL = 0.05
FACTOR = {"A": 1, "F": 4, "G": 4, "H": 1}
LABEL = {"A": "A: defaults", "F": "F: 20 epochs", "G": "G: 40 walks per node", "H": "H: half step, 10 epochs"}
CLOCKS = {"tau1": lambda p, q: p, "tau2": lambda p, q: 2 * p + 5 * q}


def curve(r: str, f, TA: dict, edges: np.ndarray):
    d, ids = np.load(IN / f"{r}.npz"), np.load(IN / f"{r}_vectors.npz")["ids"]
    sel = np.array([int(i) in TA for i in ids])
    t = FACTOR[r] * np.array([f(*TA[int(i)]) for i in ids[sel]])
    return binned_log(t, (d["trained"] / float(d["optimal"]))[sel], edges)


def main() -> None:
    TA = tables(10)
    edges = 10 ** np.arange(-7, 0.25, 0.25)
    v = {}
    for name, f in CLOCKS.items():
        xa, ya = curve("A", f, TA, edges)
        out = {}
        for r in "FGH":
            x, y = curve(r, f, TA, edges)
            inside = (x >= xa.min()) & (x <= xa.max())
            d = y[inside] - np.interp(x[inside], xa, ya)
            out[r] = {"max_abs_diff": float(np.abs(d).max()), "bins_compared": int(inside.sum())}
            if r == "H":
                pk = int(np.argmax(ya))
                out[r]["H_minus_A_at_A_peak"] = float(np.interp(xa[pk], x, y) - ya[pk])
        v[name] = out
    v["P1_tau2"] = bool(all(v["tau2"][r]["max_abs_diff"] <= TOL for r in "FG"))
    v["P1prime_tau1"] = bool(all(v["tau1"][r]["max_abs_diff"] <= TOL for r in "FG"))
    v["P2_tau2"] = bool(v["tau2"]["H"]["max_abs_diff"] <= TOL)
    (IN / "verdict_v3.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))

    setup()
    fig, axes = plt.subplots(1, 2, figsize=(PAGE * 2 / 3, 2.5), constrained_layout=True, sharey=True)
    for ax, (name, f), title in zip(axes, CLOCKS.items(), (r"vs $\tau^{(1)}$", r"vs $\tau^{(2)}$")):
        for (r, lab), c, m in zip(LABEL.items(), NETWORK_COLORS, NETWORK_MARKERS):
            x, y = curve(r, f, TA, edges)
            ax.plot(np.exp(x), y, "-", color=c, marker=m, ms=2.8, lw=1.1, label=lab)
        ax.axhline(1, color=OPTIMUM, lw=1.0, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel(f"{name} (relative)")
        panel(ax, "ab"[list(axes).index(ax)], title)
    axes[0].set_ylabel("trained / optimal balanced norm")
    axes[0].legend(fontsize=5.8, handlelength=1.6, loc="upper left")
    fig.savefig(IN / "clock_test_v3.png", dpi=300)


if __name__ == "__main__":
    main()
