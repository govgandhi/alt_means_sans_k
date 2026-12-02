"""Measure the norm peak in each grid cell and apply R1/R2 (analysis/ba_turnover_theory.md, "Reset").

Input: results/ba_mechanism/runs/ba_W{W}_E{E}_s{seed}.npz. Output: results/ba_mechanism/
peak_analysis.{json,png}. Run: .venv/bin/python -I scripts/ba_mechanism/peak_analysis.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS, OUT = ROOT / "results/ba_mechanism/runs", ROOT / "results/ba_mechanism/peak_analysis"
BUDGET = [(10, 5), (20, 5), (40, 5), (80, 5)]
SPLIT = [(40, 5), (20, 10), (10, 20)]
WIDTH, MIN_NODES = 0.125, 20


def cell_curve(W, E):
    per_seed = []
    for s in range(5):
        z = np.load(RUNS / f"ba_W{W}_E{E}_s{s}.npz")
        x, y = np.log10(z["degree"]), z["balanced_norm"] / z["balanced_norm"].mean()
        b = np.floor((x - np.log10(5)) / WIDTH + 1e-9).astype(int)
        per_seed.append({k: (x[b == k].mean(), y[b == k].mean(), (b == k).sum()) for k in np.unique(b)})
    keep = [k for k in sorted(set.intersection(*[set(c) for c in per_seed]))
            if min(c[k][2] for c in per_seed) >= MIN_NODES]
    x = np.array([np.mean([c[k][0] for c in per_seed]) for k in keep])
    m = np.array([np.mean([c[k][1] for c in per_seed]) for k in keep])
    se = np.array([np.std([c[k][1] for c in per_seed], ddof=1) / np.sqrt(5) for k in keep])
    return x, m, se


def peak(x, m):
    i = int(np.argmax(m))
    if i in (0, len(m) - 1):
        return None
    a, b, _ = np.polyfit(x[i - 1:i + 2], m[i - 1:i + 2], 2)
    return float(-b / (2 * a))


def main() -> None:
    cells = sorted(set(BUDGET + SPLIT))
    res = {}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for (W, E) in cells:
        x, m, se = cell_curve(W, E)
        res[(W, E)] = peak(x, m)
        a = ax[0] if (W, E) in BUDGET else ax[1]
        line = a.errorbar(10**x, m, se, marker="o", ms=3, label=f"W={W}, E={E}")
        if res[(W, E)] is not None:
            a.axvline(10 ** res[(W, E)], color=line[0].get_color(), ls=":", lw=1)
    budget = [(W * E, res[(W, E)]) for W, E in BUDGET]
    ok = all(p is not None for _, p in budget)
    slope = float(np.polyfit(np.log10([b for b, _ in budget]), [p for _, p in budget], 1)[0]) if ok else None
    split = [res[c] for c in SPLIT]
    spread = float(max(split) - min(split)) if None not in split else None
    r1 = slope is not None and -1.25 <= slope <= -0.75
    r2 = spread is not None and spread <= 0.1
    for a, t in zip(ax[:2], ("budget W·E at E = 5", "split at W·E = 200")):
        a.set(xscale="log", xlabel="degree", ylabel="balanced norm / mean", title=t)
        a.legend(fontsize=8)
    bb = np.array([b for b, _ in budget], float)
    ax[2].plot(bb, [10**p if p is not None else np.nan for _, p in budget], "o-", label="measured (E = 5)")
    for c in SPLIT:
        if res[c] is not None:
            ax[2].plot(200, 10 ** res[c], "s", label=f"split W={c[0]}, E={c[1]}")
    if budget[0][1] is not None:
        ax[2].plot(bb, 10 ** budget[0][1] * bb[0] / bb, "k:", label="theory ∝ 1/(W·E)")
    ax[2].set(xscale="log", yscale="log", xlabel="W·E", ylabel="peak degree",
              title=f"slope {slope if slope is None else round(slope, 2)} (theory −1); R1 {r1}, R2 {r2}")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".png"), dpi=130)
    summary = {"peaks_log10": {f"W{W}_E{E}": p for (W, E), p in res.items()},
               "R1_slope": slope, "R1_pass": r1, "R2_spread_decades": spread, "R2_pass": r2}
    OUT.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
