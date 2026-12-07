"""T1 evaluation (analysis/ba_turnover_theory.md, two-feature section). Rules as written:
(a) the low-degree rise matches: per-degree median normalized balanced norm (5 seeds pooled)
    at each integer degree 5-12 differs by <= 0.01 between N = 3x10^4 and both N = 10^4
    and N = 10^5;
(b) hub peak: the maximum of the running median (100-node windows) over degree >= 20 at
    N = 3x10^4 lies in [112, 181].
Output: results/ba_mechanism/t1_eval.{json,png}. Run: .venv/bin/python -I scripts/ba_mechanism/t1_eval.py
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

LO, HI = 112, 181


def nodes(N):
    paths = ([ROOT / f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)] if N == 10_000 else
             [ROOT / f"results/ba_mechanism/runs/ba_N{N}_W10_E5_s{s}.npz" for s in range(5)])
    d = np.concatenate([np.load(p)["x" if N == 10_000 else "degree"] for p in paths])
    y = np.concatenate([np.load(p)["balanced_norm"] / np.load(p)["balanced_norm"].mean() for p in paths])
    return d, y


def main() -> None:
    data = {N: nodes(N) for N in (10_000, 30_000, 100_000)}
    low = {N: np.array([np.median(y[d == k]) for k in range(5, 13)]) for N, (d, y) in data.items()}
    gap = float(max(np.abs(low[30_000] - low[10_000]).max(), np.abs(low[30_000] - low[100_000]).max()))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvspan(LO, HI, color="tab:green", alpha=0.15, label=f"predicted hub peak, N = 30,000 ({LO}–{HI})")
    peaks = {}
    for N, c in [(10_000, "tab:blue"), (30_000, "tab:green"), (100_000, "tab:orange")]:
        x, q = running(*data[N], window=100)
        sel = x >= 20
        i = np.argmax(np.where(sel, q[:, 1], -np.inf))
        peaks[N] = float(x[i])
        ax.plot(x, q[:, 1], color=c, lw=2, label=f"N = {N:,}: running-median max (degree ≥ 20) at {x[i]:.0f}")
        ax.fill_between(x, q[:, 0], q[:, 2], color=c, alpha=0.1)
        ax.plot(x[i], q[i, 1], "v", color=c, ms=9)
    a_ok, b_ok = gap <= 0.01, LO <= peaks[30_000] <= HI
    ax.set(xscale="log", xlabel="degree", ylabel="balanced norm / mean",
           title=f"T1: low-degree match {'PASS' if a_ok else 'FAIL'} (max gap {gap:.3f}); "
                 f"hub peak {'PASS' if b_ok else 'FAIL'} ({peaks[30_000]:.0f})")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/t1_eval.png", dpi=130)
    out = {"low_degree_max_gap": gap, "a_pass": a_ok, "peaks": peaks, "b_pass": b_ok,
           "low_degree_medians": {str(N): v.round(4).tolist() for N, v in low.items()}}
    (ROOT / "results/ba_mechanism/t1_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
