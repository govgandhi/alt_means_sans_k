"""Score v4 of the clock test (analysis/clock_expected_protocol.md, addendum v4): the scaling law of the off-optimum noise.

Per node: o2 = |balanced vector minus its part along the trained leading singular direction|^2 / optimal norm^2;
S1 = (updates relative to A) x p_i x mean step of the schedule (p_i from run A's Gensim tables). Curves: median o2
in bins of log S1 (8 per decade, >= 30 nodes).
Form o2 = a0^a E^c G(S1 a0^b E^e). For each (b, e) on the 0.05 grid, every (a, c) on the 0.05 grid is scored at once
(they only rescale log o2): score = mean over a common log-x grid of the across-run variance of log rescaled o2.
Fit set J, A, D, M, F, N; refit with A1 for A; held-out I, K predicted with G = mean of the fit set; annealing share =
median o2 of run L / run A over the same nodes (top decade of p); collapse quality = best score / A-vs-A1 score.
Output: results/clock_expected/verdict_v4.json, law_v4.png
Run: .venv/bin/python -I scripts/clock_expected/score_v4.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/paper_figs"), str(ROOT / "scripts/clock_expected")]
import matplotlib.pyplot as plt  # noqa: E402
from score import IN, tables  # noqa: E402
from style import NETWORK_COLORS, NETWORK_MARKERS, PAGE, panel, setup  # noqa: E402

# run: (step a0, epochs E, schedule mean step, updates relative to A)
RUNS = {"I": (0.00625, 5), "J": (0.0125, 5), "A": (0.025, 5), "A1": (0.025, 5), "D": (0.05, 5), "K": (0.1, 5),
        "M": (0.0125, 20), "F": (0.025, 20), "N": (0.05, 20)}
FIT, HELD = ["J", "A", "D", "M", "F", "N"], ["I", "K"]
GRID = np.round(np.arange(-1, 2.0001, 0.05), 2)
GRIDCE = np.round(np.arange(-1, 1.0001, 0.05), 2)
NX = 20


def node_curve(r: str, TA: dict, linear: bool = True):
    z, d = np.load(IN / f"{r}_vectors.npz"), np.load(IN / f"{r}.npz")
    opt = float(d["optimal"])
    qu, ru = np.linalg.qr(z["U"])
    _, rv = np.linalg.qr(z["V"])
    a, s, _ = np.linalg.svd(ru @ rv.T)
    B = qu @ a * np.sqrt(s)
    o2 = (np.linalg.norm(B[:, 1:], axis=1) / opt) ** 2
    ids = z["ids"]
    sel = np.array([int(i) in TA for i in ids])
    p = np.array([TA[int(i)][0] for i in ids[sel]])
    a0, E = RUNS.get(r, (0.025, 5))
    step = (a0 + a0 / 250) / 2 if linear else a0
    return p, (E / 5) * p * step, o2[sel]


def binned(S1: np.ndarray, o2: np.ndarray):
    e = 10 ** np.arange(np.floor(np.log10(S1.min()) * 8) / 8, np.log10(S1.max()) + 0.125, 0.125)
    idx = np.digitize(S1, e)
    keep = [b for b in np.unique(idx) if (idx == b).sum() >= 30]
    return (np.array([np.median(np.log(S1[idx == b])) for b in keep]),
            np.array([np.median(o2[idx == b]) for b in keep]))


def fit(curves: dict, runs: list[str]):
    la0 = np.array([np.log(RUNS[r][0]) for r in runs])
    lE = np.array([np.log(RUNS[r][1]) for r in runs])
    best = (np.inf, None)
    A, C = np.meshgrid(GRID, GRIDCE, indexing="ij")
    for b in GRID:
        for e in GRIDCE:
            xs = [curves[r][0] + b * la0[i] + e * lE[i] for i, r in enumerate(runs)]
            lo, hi = max(x.min() for x in xs), min(x.max() for x in xs)
            if hi - lo < np.log(10) * 0.5:  # need at least half a decade of overlap
                continue
            g = np.linspace(lo, hi, NX)
            Y = np.array([np.interp(g, xs[i], np.log(curves[r][1])) for i, r in enumerate(runs)])  # runs x NX
            # log rescaled = Y - a*la0 - c*lE, for every (a, c): variance across runs, mean over grid
            R = Y[None, None] - A[..., None, None] * la0[None, None, :, None] - C[..., None, None] * lE[None, None, :, None]
            score = R.var(axis=2).mean(axis=2)
            i, j = np.unravel_index(np.argmin(score), score.shape)
            if score[i, j] < best[0]:
                best = (float(score[i, j]), {"a": float(GRID[i]), "b": float(b), "c": float(GRIDCE[j]), "e": float(e),
                                             "grid": g, "G": (R[i, j]).mean(axis=0)})
    return best


def main() -> None:
    TA = tables(10)
    nodes = {r: node_curve(r, TA, linear=True) for r in RUNS}
    curves = {r: binned(nodes[r][1], nodes[r][2]) for r in RUNS}
    score, P = fit(curves, FIT)
    score1, P1 = fit(curves, ["J", "A1", "D", "M", "F", "N"])
    # seed spread and tolerance
    xa, ya = curves["A"]
    xb, yb = curves["A1"]
    common = np.linspace(max(xa.min(), xb.min()), min(xa.max(), xb.max()), NX)
    ia, ib = np.interp(common, xa, ya), np.interp(common, xb, yb)
    T = 3 * float(np.median(np.abs(ia - ib)))
    seed_score = float(np.var(np.log([ia, ib]), axis=0).mean())
    held = {}
    for r in HELD:
        a0, E = RUNS[r]
        x = curves[r][0] + P["b"] * np.log(a0) + P["e"] * np.log(E)
        inside = (x >= P["grid"].min()) & (x <= P["grid"].max())
        pred = np.exp(np.interp(x[inside], P["grid"], P["G"])) * a0 ** P["a"] * E ** P["c"]
        dev = np.abs(pred - curves[r][1][inside])
        held[r] = {"max_abs_dev": float(dev.max()) if dev.size else None, "bins": int(inside.sum()),
                   "within_T": bool(dev.size and dev.max() <= T)}
    # annealing share: same nodes (top decade of p in A)
    L = node_curve("L", TA, linear=False)
    pA, _, oA = nodes["A"]
    pL, _, oL = L
    topA, topL = pA >= pA.max() / 10, pL >= pA.max() / 10
    share = float(np.median(oL[topL]) / np.median(oA[topA]))
    v = {"fit": {k: P[k] for k in "abce"}, "fit_score": score, "fit_with_A1": {k: P1[k] for k in "abce"},
         "fit_score_with_A1": score1, "seed_tolerance_T": T, "seed_score": seed_score,
         "collapse_quality": score / seed_score if seed_score > 0 else None, "held_out": held,
         "annealing_share_L_over_A_top_decade": share}
    (IN / "verdict_v4.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))

    setup()
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(PAGE * 2 / 3, 2.6), constrained_layout=True)
    order = ["I", "J", "A", "D", "K", "M", "F", "N"]
    cols = dict(zip(order, NETWORK_COLORS + ["#000000", "#999999"]))
    mks = dict(zip(order, NETWORK_MARKERS + ["X", "*"]))
    for r in order:
        a0, E = RUNS[r]
        x, y = curves[r]
        ls = "--" if r in HELD else "-"
        lab = f"{r}: step {a0}, {E} ep" + (" (held out)" if r in HELD else "")
        ax0.plot(np.exp(x), y, ls, color=cols[r], marker=mks[r], ms=2.6, lw=1.0, label=lab)
        ax1.plot(np.exp(x + P["b"] * np.log(a0) + P["e"] * np.log(E)), y / (a0 ** P["a"] * E ** P["c"]), ls,
                 color=cols[r], marker=mks[r], ms=2.6, lw=1.0)
    ax1.plot(np.exp(P["grid"]), np.exp(P["G"]), color="#000000", lw=2.0, alpha=0.3, zorder=0)
    for ax in (ax0, ax1):
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax0.set_xlabel(r"exposure $S_1=\sum\alpha$ (relative)")
    ax0.set_ylabel("off-optimum part $o^2$")
    ax1.set_xlabel(rf"$S_1\,\alpha_0^{{{P['b']:.2f}}}E^{{{P['e']:.2f}}}$")
    ax1.set_ylabel(rf"$o^2/(\alpha_0^{{{P['a']:.2f}}}E^{{{P['c']:.2f}}})$")
    panel(ax0, "a", "Measured")
    panel(ax1, "b", "Rescaled by the fitted law")
    ax0.legend(fontsize=5.2, handlelength=1.8, loc="lower center")
    fig.savefig(IN / "law_v4.png", dpi=300)


if __name__ == "__main__":
    main()
