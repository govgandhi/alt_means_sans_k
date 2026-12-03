"""Model vs Gensim norm-degree curves for the Fig. 1(d) settings (spec: analysis/ba_turnover_theory.md,
"Minimal model, end to end").

Rows: defaults E5/E10/E20, alpha/2, PNAS, Schakel & Wilson. Columns: total balanced norm vs degree,
flat part o2 vs degree (both linear y; 8 log bins per decade, bins need >= 10 nodes in every seed;
mean over seeds of per-seed bin medians, band = min-max over seeds; n per bin printed), and per-hub
trajectories (10 highest-degree nodes, seed 0; Gensim tracking where it exists, Fig. 1(d) corpus s0).
Printed per curve: peak bin (degree) and fall slope (OLS of total norm on log10 degree, peak to last bin,
per decade).
Usage: .venv-toy/bin/python -I scripts/ba_mechanism/minimal_plot.py C [SEEDS]
Output: results/ba_mechanism/minimal/curves_c<C>.png and curves_c<C>.json
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "results/ba_mechanism/minimal"
N0 = {"A": 1.313143, "B": 1.268597, "SW": 1.284452}
ROWS = [  # setting, n0 key, Gensim files (seeds), tracking file for hubs
    ("defaults_E5", "A", [f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)], "tr_a025_E5"),
    ("defaults_E10", "A", [f"results/ba_mechanism/runs/ba_W10_E10_s{s}.npz" for s in range(3)], "tr_a025_E10"),
    ("defaults_E20", "A", [f"results/ba_mechanism/runs/ba_W10_E20_s{s}.npz" for s in range(3)], "tr_a025_E20"),
    ("half_alpha_E5", "A", [f"results/ba_mechanism/runs/ba_W10_E5_s{s}_alpha0.0125.npz" for s in range(5)], None),
    ("pnas", "B", [f"results/step0/runs/ba_B_s{s}.npz" for s in range(5)], None),
    ("sw", "SW", [f"results/step0/runs/ba_SW_s{s}.npz" for s in range(5)], None),
]
EDGES = 10 ** np.arange(np.log10(5), np.log10(1000), 1 / 8)


def gensim(path):
    d = np.load(ROOT / path, allow_pickle=True)
    return (d["x"] if "x" in d else d["degree"]).astype(float), d["balanced_norm"].astype(float)


def binned(curves):
    """curves: list of (degree, y). Returns centers, seed-mean, min, max, n per bin (seed 0)."""
    keep = [(lo, hi) for lo, hi in zip(EDGES[:-1], EDGES[1:]) if all(((k >= lo) & (k < hi)).sum() >= 10 for k, _ in curves)]
    med = np.array([[np.median(y[(k >= lo) & (k < hi)]) for lo, hi in keep] for k, y in curves])
    n = [int(((curves[0][0] >= lo) & (curves[0][0] < hi)).sum()) for lo, hi in keep]
    return np.sqrt([lo * hi for lo, hi in keep]), med.mean(0), med.min(0), med.max(0), n


def shape(x, y):
    i = int(np.argmax(y))
    slope = float(np.polyfit(np.log10(x[i:]), y[i:], 1)[0]) if len(x) - i >= 2 else float("nan")
    return float(x[i]), slope


def main() -> None:
    cap = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    fig, axes = plt.subplots(len(ROWS), 3, figsize=(18, 4.2 * len(ROWS)))
    out = {}
    for row, (setting, key, gfiles, track) in zip(axes, ROWS):
        n0 = N0[key]
        mfiles = [M / f"{setting}_c{cap}_s{s}.npz" for s in seeds]
        mfiles = [f for f in mfiles if f.exists()]
        gfiles = [f for f in gfiles if (ROOT / f).exists()]
        res = {}
        for col, (what, tf) in enumerate((("total", lambda o2: np.sqrt(n0**2 + np.maximum(o2, -n0**2))), ("o2", lambda o2: o2))):
            ax = row[col]
            for label, curves, color in (
                ("model", [(np.load(f)["degree"], tf(np.load(f)["o2"][-1])) for f in mfiles], "tab:blue"),
                ("Gensim", [(k, tf(b**2 - n0**2)) for k, b in map(gensim, gfiles)], "k"),
            ):
                if not curves:
                    continue
                x, mu, lo, hi, n = binned(curves)
                ax.fill_between(x, lo, hi, color=color, alpha=0.2, linewidth=0)
                ax.plot(x, mu, "o-", ms=3, color=color, label=f"{label} ({len(curves)} seeds)")
                pk, sl = shape(x, mu)
                res[f"{label}_{what}"] = {"x": x.tolist(), "mean": mu.tolist(), "n": n, "peak_degree": pk, "fall_slope_per_decade": sl}
                ax.text(0.02, 0.97 - 0.07 * (label == "Gensim"), f"{label}: peak k≈{pk:.0f}, fall {sl:+.3f}/decade",
                        transform=ax.transAxes, va="top", fontsize=8, color=color)
                if col == 0 and label == "Gensim":
                    for xi, ni in zip(x, n):
                        ax.annotate(str(ni), (xi, 0), xycoords=("data", "axes fraction"), fontsize=6, ha="center", va="bottom", color="0.4")
            if col == 0:
                ax.axhline(n0, color="0.5", ls=":", lw=1, label=f"optimum n0 = {n0:.3f}")
            ax.set(xscale="log", xlabel="degree (n per bin, seed 0, along the bottom)" if col == 0 else "degree",
                   ylabel="balanced norm" if col == 0 else "flat part o² = norm² − n0²",
                   title=f"{setting}: {'total balanced norm' if col == 0 else 'flat part o²'}, model (c = {cap}) vs Gensim")
            ax.legend(fontsize=8, loc="lower right")
        ax = row[2]
        if mfiles:
            d = np.load(mfiles[0])
            top = np.argsort(d["degree"])[-10:]
            for i in top:
                ax.plot(d["tau"], d["o2"][:, i], color="tab:blue", lw=1, alpha=0.7)
        if track and (ROOT / f"results/ba_mechanism/side_tracking/{track}.npz").exists():
            t = np.load(ROOT / f"results/ba_mechanism/side_tracking/{track}.npz")
            E = int(track.split("E")[1])
            tau = E * (0.025 * t["frac"] - (0.025 - 1e-4) * t["frac"] ** 2 / 2)
            for i in np.argsort(t["k"])[-10:]:
                ax.plot(tau, t["tot"][:, i] ** 2 - n0**2, color="k", lw=1, ls="--", alpha=0.7)
        ax.set(xlabel="accumulated learning τ", ylabel="o² of the 10 highest-degree nodes",
               title=f"{setting}: per-hub trajectories (blue model s0; black dashed Gensim s0 where tracked)")
        out[setting] = res
    fig.tight_layout()
    fig.savefig(M / f"curves_c{cap}.png", dpi=110)
    (M / f"curves_c{cap}.json").write_text(json.dumps(out, indent=1))
    for s, r in out.items():
        print(s, {k: (round(v["peak_degree"]), round(v["fall_slope_per_decade"], 3)) for k, v in r.items()})


if __name__ == "__main__":
    main()
