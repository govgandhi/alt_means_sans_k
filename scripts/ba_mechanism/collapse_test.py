"""Iteration 7 collapse test (analysis/ba_turnover_theory.md): y = (norm^2 - n0^2) k W vs x = alpha E k W.

Uses every existing run (no training). n0 from theory.py per run's Gensim counts when saved,
else the N = 10^4 setting-A value 1.3131. Output: results/ba_mechanism/collapse_test.{png,json}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/step0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flat_directions import balanced  # noqa: E402
from theory import scores  # noqa: E402

R = ROOT / "results/ba_mechanism/runs"
V = ROOT / "results/ba_mechanism/vectors"
N0_DEFAULT = 1.313143156823664


def level(counts):
    s = scores(counts.astype(float), 1e-3, 0.75)
    return float(np.mean(s**2) ** 0.25)


def load_norm_runs(paths, key):
    d, y, n0 = [], [], []
    for p in paths:
        z = np.load(p)
        d.append(z[key])
        y.append(z["balanced_norm"])
        n0.append(level(z["counts"]) if "counts" in z.files else N0_DEFAULT)
    return np.concatenate(d), np.concatenate(y), float(np.mean(n0))


def load_vector_runs(paths):
    d, y = [], []
    for p in paths:
        z = np.load(p)
        d.append(z["degree"])
        y.append(np.linalg.norm(balanced(z["center"].astype(np.float64), z["context"].astype(np.float64)), axis=1))
    return np.concatenate(d), np.concatenate(y), N0_DEFAULT


def conditions():
    S = range(5)
    return [
        ("N=1e4 α=.025 W10 E5", 0.025, 10, 5, load_norm_runs([ROOT / f"results/step0/runs/ba_A_s{s}.npz" for s in S], "x")),
        ("N=1e4 α=.025 W20 E5 (s0)", 0.025, 20, 5, load_norm_runs([R / "ba_W20_E5_s0.npz"], "degree")),
        ("N=1e4 α=.025 W50 E1", 0.025, 50, 1, load_vector_runs([V / f"ba_W50_E1_s{s}_alpha0.025.npz" for s in S])),
        ("N=1e4 α=.0125 W10 E5", 0.0125, 10, 5, load_norm_runs([R / f"ba_W10_E5_s{s}_alpha0.0125.npz" for s in S], "degree")),
        ("N=1e4 α=.0125 W10 E10", 0.0125, 10, 10, load_norm_runs([R / f"ba_W10_E10_s{s}_alpha0.0125.npz" for s in S], "degree")),
        ("N=1e4 α=.0125 W20 E5", 0.0125, 20, 5, load_norm_runs([R / f"ba_W20_E5_s{s}_alpha0.0125.npz" for s in S], "degree")),
        ("N=3e4 α=.025 W10 E5", 0.025, 10, 5, load_norm_runs([R / f"ba_N30000_W10_E5_s{s}.npz" for s in S], "degree")),
        ("N=1e5 α=.025 W10 E5", 0.025, 10, 5, load_norm_runs([R / f"ba_N100000_W10_E5_s{s}.npz" for s in S], "degree")),
    ]


def main() -> None:
    conds = conditions()
    edges = np.arange(-1.0, 4.0, 0.1)
    meds, hub_meds, fig = {}, {}, plt.figure(figsize=(10, 6))
    cmap = plt.cm.tab10
    for i, (name, a, W, E, (d, y, n0)) in enumerate(conds):
        x = np.log10(a * E * d * W)
        yy = (y**2 - n0**2) * d * W
        hub = (a == 0.025) & (d >= 80)
        for sel, store in ((~hub, meds), (hub, hub_meds)):
            b = np.digitize(x[sel], edges)
            for k in np.unique(b):
                m = b == k
                if m.sum() >= 20:
                    store.setdefault(int(k), {})[name] = float(np.median(yy[sel][m]))
        o = np.random.default_rng(0).permutation(len(x))[:4000]
        plt.scatter(10 ** x[o], yy[o], s=2, alpha=0.15, color=cmap(i))
        bx = sorted(k for k in meds if name in meds[k])
        plt.plot([10 ** (edges[k - 1] + 0.05) for k in bx], [meds[k][name] for k in bx], "o-", ms=3, color=cmap(i), label=name)
        hx = sorted(k for k in hub_meds if name in hub_meds[k])
        if hx:
            plt.plot([10 ** (edges[k - 1] + 0.05) for k in hx], [hub_meds[k][name] for k in hx], "x", ms=8, color=cmap(i))
    multi = {k: v for k, v in meds.items() if len(v) >= 2}
    spreads = {k: (max(v.values()) - min(v.values())) / np.mean(list(v.values())) for k, v in multi.items()}
    share = float(np.mean([s <= 0.40 for s in spreads.values()])) if spreads else 0.0
    below = [hv < np.mean(list(meds[k].values())) for k, h in hub_meds.items() if k in meds for hv in h.values()]
    cap_share = float(np.mean(below)) if below else None
    c1, c2 = share >= 0.8, cap_share is not None and cap_share >= 0.8
    plt.xscale("log")
    plt.yscale("symlog", linthresh=1)
    plt.xlabel("x = α·E·k·W")
    plt.ylabel("y = (norm² − n0²)·k·W")
    plt.title(f"It. 7 collapse: (i) {'PASS' if c1 else 'FAIL'} ({share:.0%} of {len(spreads)} shared bins within ±20%); "
              f"(ii) cap {'PASS' if c2 else 'FAIL'} ({cap_share if cap_share is None else f'{cap_share:.0%}'} below)", fontsize=9)
    plt.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    plt.savefig(ROOT / "results/ba_mechanism/collapse_test.png", dpi=130)
    out = {"n0": {c[0]: c[4][2] for c in conds}, "shared_bins": len(spreads), "share_within_20pct": share,
           "spreads": {f"{edges[k-1]:.1f}": round(s, 3) for k, s in sorted(spreads.items())},
           "cap_share_below": cap_share, "C1_pass": bool(c1), "C2_pass": bool(c2), "pass": bool(c1 and c2)}
    (ROOT / "results/ba_mechanism/collapse_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
