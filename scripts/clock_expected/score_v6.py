"""Score the v6 predictions (analysis/clock_expected_protocol.md): peak position and height of the off-optimum noise.

Peak = argmax of median o2 in bins of log S1 (score_v4.binned). Predictions: results/clock_expected/predictions_v6.json.
Output: results/clock_expected/verdict_v6.json, peaks_v6.png
Run: .venv/bin/python -I scripts/clock_expected/score_v6.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "paper_figs"), str(Path(__file__).resolve().parent)]
import matplotlib.pyplot as plt  # noqa: E402
import score_v4 as s4  # noqa: E402
from style import NETWORK_COLORS, OPTIMUM, PAGE, panel, setup  # noqa: E402

s4.RUNS.update({"R": (0.035, 5), "S": (0.07, 5)})
FIVE = ["J", "A", "A1", "D", "K"]


def peak(r, TA):
    x, y = s4.binned(*s4.node_curve(r, TA)[1:])
    i = int(np.argmax(y))
    return float(x[i] / np.log(10)), float(y[i]), x, y


def main() -> None:
    TA = s4.tables(10)
    pred = json.loads((s4.IN / "predictions_v6.json").read_text())
    v = {}
    for r in "RS":
        pos, h, _, _ = peak(r, TA)
        pp, ph = pred[r]["peak_log10_S1"], pred[r]["peak_o2"]
        v[r] = {"position": {"predicted": pp, "measured": pos, "diff_decades": pos - pp, "pass": abs(pos - pp) <= 0.2},
                "height": {"predicted": ph, "measured": h, "rel_diff": h / ph - 1, "pass": abs(h / ph - 1) <= 0.15}}
    (s4.IN / "verdict_v6.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))

    setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE * 2 / 3, 2.4), constrained_layout=True)
    for r, c in zip(FIVE + ["R", "S"], NETWORK_COLORS + ["#000000", "#999999"]):
        pos, h, x, y = peak(r, TA)
        step = s4.RUNS[r][0]
        a.plot(np.exp(x), y, "-", color=c, lw=1.0, label=f"{r}: step {step}" + (" (predicted)" if r in "RS" else ""))
        mk = "*" if r in "RS" else "o"
        b.plot(step, 10 ** pos, mk, color=c, ms=6 if r in "RS" else 4)
        if r in "RS":
            b.plot(step, 10 ** pred[r]["peak_log10_S1"], "x", color=OPTIMUM, ms=6)
            b.errorbar(step, 10 ** pred[r]["peak_log10_S1"], yerr=[[10 ** pred[r]["peak_log10_S1"] * (1 - 10 ** -0.2)],
                       [10 ** pred[r]["peak_log10_S1"] * (10 ** 0.2 - 1)]], fmt="none", ecolor=OPTIMUM, capsize=2, lw=0.8)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_yscale("log")
    a.set_xlabel(r"exposure $S_1$ (relative)")
    a.set_ylabel("off-optimum part $o^2$")
    b.set_xlabel("starting step")
    b.set_ylabel(r"$S_1$ at the peak")
    a.legend(fontsize=5.4, handlelength=1.6)
    panel(a, "a", "Noise curves, 5 epochs")
    panel(b, "b", "Peak position: measured (dots, stars) vs predicted (x, 0.2-decade bar)")
    fig.savefig(s4.IN / "peaks_v6.png", dpi=300)


if __name__ == "__main__":
    main()
