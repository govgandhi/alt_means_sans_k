"""Whole-curve peak location for N = 10^5 cells (analysis/ba_turnover_theory.md, "N = 10^5 grid").

Curve: normalized balanced norm in log10-degree bins of width 1/8 decade, keeping bins with
>= 20 nodes in every seed. Peak: argmax of a degree-4 polynomial in log10(degree) fitted to
all kept bins, on a 1000-point grid. Interior if >= 0.1 decade from both ends of the binned
range. Fitted to the seed-mean curve (reported peak) and to each seed (s.e.).
Usage: .venv/bin/python -I scripts/ba_mechanism/peak_fit.py W,E [W,E ...]
Output: results/ba_mechanism/peak_fit_N100000.{json,png}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS, OUT = ROOT / "results/ba_mechanism/runs", ROOT / "results/ba_mechanism/peak_fit_N100000"
N, SEEDS, WIDTH, MIN_NODES, DEG, EDGE = 100_000, range(5), 0.125, 20, 4, 0.1


def binned(W, E, paths=None):
    per_seed = []
    for path in paths or [RUNS / f"ba_N{N}_W{W}_E{E}_s{s}.npz" for s in SEEDS]:
        z = np.load(path)
        deg = z["degree"] if "degree" in z.files else z["x"]
        x, y = np.log10(deg), z["balanced_norm"] / z["balanced_norm"].mean()
        b = np.floor((x - np.log10(5)) / WIDTH + 1e-9).astype(int)
        per_seed.append({k: (x[b == k].mean(), y[b == k].mean(), (b == k).sum()) for k in np.unique(b)})
    keep = [k for k in sorted(set.intersection(*[set(c) for c in per_seed]))
            if min(c[k][2] for c in per_seed) >= MIN_NODES]
    x = np.array([np.mean([c[k][0] for c in per_seed]) for k in keep])
    ys = np.array([[c[k][1] for k in keep] for c in per_seed])
    return x, ys


def fit_peak(x, y):
    coef = np.polyfit(x, y, DEG)
    g = np.linspace(x.min(), x.max(), 1000)
    p = g[np.argmax(np.polyval(coef, g))]
    return float(p), bool(x.min() + EDGE <= p <= x.max() - EDGE), coef


def main() -> None:
    cells = [tuple(map(int, c.split(","))) for c in sys.argv[1:]]
    res, fig = {}, plt.figure(figsize=(7, 4.5))
    for W, E in cells:
        x, ys = binned(W, E)
        p, interior, coef = fit_peak(x, ys.mean(0))
        per_seed = [fit_peak(x, y)[0] for y in ys]
        res[f"W{W}_E{E}"] = {"log10_peak": p, "peak_degree": 10**p, "interior": interior,
                             "per_seed_log10": per_seed,
                             "se_log10": float(np.std(per_seed, ddof=1) / np.sqrt(len(per_seed))),
                             "range_log10": [float(x.min()), float(x.max())]}
        line = plt.errorbar(10**x, ys.mean(0), ys.std(0, ddof=1) / np.sqrt(len(ys)), fmt="o", ms=3,
                            label=f"W={W}, E={E}: peak {10**p:.0f}{'' if interior else ' (edge)'}")
        g = np.linspace(x.min(), x.max(), 200)
        plt.plot(10**g, np.polyval(coef, g), color=line[0].get_color(), lw=1)
        plt.axvline(10**p, color=line[0].get_color(), ls=":", lw=1)
    plt.xscale("log")
    plt.xlabel("degree")
    plt.ylabel("balanced norm / mean")
    plt.title(f"Expected BA graph, N = {N:,}, Gensim defaults (5 seeds)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    tag = "_".join(f"W{W}E{E}" for W, E in cells)
    plt.savefig(OUT.parent / f"{OUT.name}_{tag}.png", dpi=130)
    (OUT.parent / f"{OUT.name}_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
