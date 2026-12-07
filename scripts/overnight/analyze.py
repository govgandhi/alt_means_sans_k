"""Figures and frozen pass rules for the overnight runs (analysis/overnight_spec.md).

Input: OUT/SETTING/reduced.npz (scripts/overnight/reduce.py) and frozen.json / stats.json per graph x setting,
copied from the servers under results/overnight/{blog,models/<graph>}/SETTING/.
Output (results/overnight/): fig_A_shapes.png, fig_B_clock.png, fig_C_prediction.png, fig_D_optima.png,
fig_E_departure.png, rules.json (every rule's numbers and verdict).
Binning: stage.bins (4 log bins per decade, >= 10 nodes); per bin, the median over nodes of the 5-seed median.
Clock axis per bin: median of log c_i (or log lam_i c_i); points before epoch 0.5 (clock 0) are excluded.
Run: python -I scripts/overnight/analyze.py
"""
import json
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results/overnight"
WINDOWS = {"w3": 3, "defaults": 5, "w7": 7, "w10": 10}
MODELS = ("rrg", "block", "neutral", "assort", "disassort")
TRIO = ("neutral", "assort", "disassort")
EPOCHS, TOL = (5, 10, 15, 20), 0.05
CLOCK_NOTE = "clock from epoch 0.5"
WCOL = dict(zip(WINDOWS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")))
GCOL = dict(zip(MODELS, ("#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4")))
ECOL = dict(zip(EPOCHS, plt.cm.Greys(np.linspace(0.4, 0.95, 4))))
EMARK = dict(zip(EPOCHS, "o^sD"))


def bins(deg: np.ndarray) -> tuple[np.ndarray, list]:
    e = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, e)
    return idx, [b for b in np.unique(idx) if (idx == b).sum() >= 10]


def load(graph: str, setting: str) -> dict:
    d = IN / ("blog" if graph == "blog" else f"models/{graph}") / setting
    z = dict(np.load(d / "reduced.npz"))
    z["live"] = z["E5_opt_length"] > 0
    z["idx"], z["keep"] = bins(np.where(z["live"], z["degree"], 0))
    z["keep"] = [b for b in z["keep"] if b > 0]
    for f in ("frozen.json", "stats.json"):
        z[f] = json.loads((d / f).read_text()) if (d / f).exists() else {}
    return z


def curves(z: dict, E: int, axis: str) -> dict:
    """Per degree bin: (x = median log clock, r = median fraction reached) at points with clock > 0."""
    r, c = z[f"E{E}_r"], z[f"E{E}_clock"].astype(np.float64)
    if axis == "lam":
        c = c * z["lam"][None, :]
    out = {}
    for b in z["keep"]:
        m = (z["idx"] == b) & z["live"]
        ok = c[:, m].min(1) > 0
        out[b] = (np.median(np.log(c[ok][:, m]), 1), np.median(r[ok][:, m], 1))
    return out


def gap(a: tuple, b: tuple, n: int = 60) -> float | None:
    lo, hi = max(a[0].min(), b[0].min()), min(a[0].max(), b[0].max())
    if hi <= lo:
        return None
    x = np.linspace(lo, hi, n)
    return float(np.abs(np.interp(x, *a) - np.interp(x, *b)).max())


def ref_curve(cs: list, nb: int = 40) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([c[0] for c in cs])
    y = np.concatenate([c[1] for c in cs])
    e = np.linspace(x.min(), x.max(), nb + 1)
    k = np.clip(np.digitize(x, e) - 1, 0, nb - 1)
    xs = np.array([x[k == i].mean() for i in range(nb) if (k == i).any()])
    ys = np.array([np.median(y[k == i]) for i in range(nb) if (k == i).any()])
    return xs, ys


def dev(c: tuple, g: tuple) -> tuple[float, float]:
    """Largest |r - g| inside g's range, and the share of the curve's points inside that range."""
    inside = (c[0] >= g[0].min()) & (c[0] <= g[0].max())
    if not inside.any():
        return float("nan"), 0.0
    return float(np.abs(c[1][inside] - np.interp(c[0][inside], *g)).max()), float(inside.mean())


def binned(z: dict, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = [(z["idx"] == b) & z["live"] for b in z["keep"]]
    return np.array([np.exp(np.log(z["degree"][k]).mean()) for k in m]), np.array([np.median(y[k]) for k in m])


def clock_rules(B: dict, axis: str) -> dict:
    C = {(s, E): curves(B[s], E, axis) for s in WINDOWS for E in EPOCHS}
    within = {}
    for s in WINDOWS:
        gs = [g for E1, E2 in combinations(EPOCHS, 2) for b in C[s, E1] if b in C[s, E2]
              if (g := gap(C[s, E1][b], C[s, E2][b])) is not None]
        own = ref_curve([c for E in EPOCHS for c in C[s, E].values()])
        within[s] = dict(same_bin_across_epochs=max(gs), one_curve_within_window=max(dev(c, own)[0] for E in EPOCHS for c in C[s, E].values()))
    allc = [c for v in C.values() for c in v.values()]
    g = ref_curve(allc)
    same_bin = [x for (s1, E1), (s2, E2) in combinations(C, 2) for b in C[s1, E1] if b in C[s2, E2]
                if (x := gap(C[s1, E1][b], C[s2, E2][b])) is not None]
    one = max(dev(c, g)[0] for c in allc)
    fit = ref_curve([c for s in ("defaults", "w7") for E in (5, 10, 15) for c in C[s, E].values()])
    pred = {}
    for s in WINDOWS:
        for E in EPOCHS:
            if s in ("defaults", "w7") and E != 20:
                continue
            ds = [dev(c, fit) for c in C[s, E].values()]
            pred[f"{s}_E{E}"] = dict(max_error_inside_fit_range=float(np.nanmax([d[0] for d in ds])),
                                     share_of_points_inside_fit_range=float(np.mean([d[1] for d in ds])))
    fails = [k for k, v in within.items() if v["same_bin_across_epochs"] > TOL]
    return dict(curves=C, ref=g, fit=fit, within_window=within, same_bin_any_runs=max(same_bin), one_curve_all=one,
                strong_pass=max(same_bin) <= TOL and one <= TOL,
                fallback_pass=all(v["same_bin_across_epochs"] <= TOL and v["one_curve_within_window"] <= TOL for v in within.values()),
                clock_law_fails_in=fails, prediction=pred,
                prediction_pass=all(v["max_error_inside_fit_range"] <= TOL for v in pred.values()))


def main() -> None:
    B = {s: load("blog", s) for s in WINDOWS}
    G = {g: load(g, "defaults") for g in MODELS}
    rules = {"D": {f"blog_{s}": B[s]["stats.json"].get("D_negative_weight_below_minus6") for s in WINDOWS}
             | {g: G[g]["stats.json"].get("D_negative_weight_below_minus6") for g in MODELS}}
    rules["loss_gap_final"] = {f"{k}_E{E}": float(np.median(z[f"E{E}_loss"]) / z["opt_loss"] - 1)
                               for k, z in ({f"blog_{s}": B[s] for s in WINDOWS} | G).items() for E in EPOCHS}
    R = {a: clock_rules(B, a) for a in ("c", "lam")}
    for a, v in R.items():
        rules[f"clock_{a}"] = {k: v[k] for k in ("within_window", "same_bin_any_runs", "one_curve_all", "strong_pass",
                                                  "fallback_pass", "clock_law_fails_in", "prediction", "prediction_pass")}
    model_clock = {}
    for a in ("c", "lam"):
        cs = {g: [c for E in EPOCHS for c in curves(G[g], E, a).values()] for g in MODELS}
        model_clock[a] = {g: max(dev(c, R[a]["ref"])[0] for c in v) for g, v in cs.items()}
    rules["model_graphs_vs_blog_curve_max_dev"] = model_clock
    rules["overshoot_max_r"] = {f"{k}_E{E}": float(np.nanmax([np.median(z[f"E{E}_r"][:, (z["idx"] == b) & z["live"]], 1).max() for b in z["keep"]]))
                                for k, z in ({f"blog_{s}": B[s] for s in WINDOWS} | G).items() for E in EPOCHS}

    L = G["rrg"]["E5_opt_length"]
    p5, p95 = np.percentile(L, [5, 95])
    rules["rule3_rrg"] = dict(p5=float(p5), p95=float(p95), spread=float(p95 / p5 - 1), passed=bool(p95 / p5 - 1 < 0.05))
    z = G["block"]
    bs = np.load(IN / "models/block/nodes.npz")["block_size"]
    L = z["E5_opt_length"]
    by_deg = {}
    for d in np.unique(z["degree"]):
        m = z["degree"] == d
        if min(((bs == 250) & m).sum(), ((bs == 2000) & m).sum()) >= 10:
            by_deg[int(d)] = dict(n250=int(((bs == 250) & m).sum()), n2000=int(((bs == 2000) & m).sum()),
                                  L250=float(np.median(L[(bs == 250) & m])), L2000=float(np.median(L[(bs == 2000) & m])))
    pl = z["frozen.json"]["predicted_longer"]
    other = 2000 if pl == 250 else 250
    rules["rule4_block"] = dict(predicted_longer=pl, by_degree=by_deg,
                                passed=all(v[f"L{pl}"] > v[f"L{other}"] for v in by_deg.values()) and bool(by_deg))
    meds = {}
    for g in TRIO:
        dz, Lb = binned(G[g], G[g]["E5_opt_length"])
        _, Kb = binned(G[g], G[g]["kl_q"])
        meds[g] = dict(zip(G[g]["keep"], zip(dz, Lb, Kb)))
    shared = sorted(set.intersection(*(set(m) for m in meds.values())))
    match = [list(np.argsort([meds[g][b][1] for g in TRIO])) == list(np.argsort([meds[g][b][2] for g in TRIO])) for b in shared]
    frozen_ok = all(np.allclose([meds[g][b][2] for b in shared], G[g]["frozen.json"]["kl_median_by_bin"][:len(shared)], rtol=1e-6)
                    for g in TRIO)
    rules["rule5_trio"] = dict(bins=[float(meds["neutral"][b][0]) for b in shared],
                               opt_length={g: [meds[g][b][1] for b in shared] for g in TRIO},
                               kl={g: [meds[g][b][2] for b in shared] for g in TRIO}, order_matches=match,
                               share=float(np.mean(match)), passed=bool(np.mean(match) >= 0.8),
                               kl_equals_frozen_json=bool(frozen_ok))
    dep = {}
    for g in TRIO:
        s5 = 1 - binned(G[g], G[g]["E5_r"][-1])[1]
        s20 = 1 - binned(G[g], G[g]["E20_r"][-1])[1]
        dep[g] = dict(shortfall_E5=s5.tolist(), shortfall_E20=s20.tolist(),
                      passed=bool(np.argmax(s5) == 0 and s20[0] < s5[0]))
    rules["rule6_departure"] = dep
    (IN / "rules.json").write_text(json.dumps(rules, indent=1, default=float))

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                         "font.size": 9, "legend.frameon": False})
    # A: shapes
    fig, ax = plt.subplots(2, 5, figsize=(17, 7.5), constrained_layout=True)
    names = dict(rrg="random regular (degree 20)", block="block model (degree 20,\nblocks of 250 / 2000)",
                 neutral="BA degrees, rewired\nneutral (r = -0.03)", assort="BA degrees, rewired\nassortative (r = +0.21)",
                 disassort="BA degrees, rewired\ndisassortative (r = -0.17)")
    for a, s in zip(ax[0], WINDOWS):
        z = B[s]
        for E in EPOCHS:
            a.plot(*binned(z, z[f"E{E}_r"][-1] * z["E5_opt_length"]), "-", marker=EMARK[E], ms=4, color=ECOL[E], lw=1.5, label=f"{E} epochs")
        a.plot(*binned(z, z["E5_opt_length"]), "k--", lw=1.5, label="exact optimum")
        a.set(xscale="log", title=f"window {WINDOWS[s]}: BlogCatalog\n(N = {len(z['degree'])}, real graph)", xlabel="degree", ylabel="length (balanced split)")
    ax[0, 4].axis("off")
    ax[0, 4].legend(*ax[0, 0].get_legend_handles_labels(), loc="upper left", fontsize=9, title="both rows")
    ax[0, 4].text(0, 0.05, "Epochs 5-20 overlap on the model graphs:\nby epoch 5, median trained/optimal length\nis 1.01 (regular, block), 1.02 (neutral),\n"
                  "1.02 (disassortative), 1.04 (assortative).", transform=ax[0, 4].transAxes, fontsize=8)
    rng = np.random.default_rng(0)
    for a, g in zip(ax[1, :2], ("rrg", "block")):
        z = G[g]
        groups = [(None, np.ones(len(z["degree"]), bool))] if g == "rrg" else [(sz, bs == sz) for sz in (250, 2000)]
        for j, (sz, m) in enumerate(groups):
            off = 0 if sz is None else (-0.18, 0.18)[j]
            col = "k" if sz is None else ("#2a78d6", "#eb6834")[j]
            for i, (lab, L) in enumerate([("optimum", z["E5_opt_length"])] + [(f"{E}", z[f"E{E}_r"][-1] * z["E5_opt_length"]) for E in EPOCHS]):
                pick = rng.choice(np.flatnonzero(m), min(400, m.sum()), replace=False)
                a.scatter(i + off + rng.uniform(-0.12, 0.12, len(pick)), L[pick], s=3, alpha=0.25, color=col, lw=0,
                          label=(f"blocks of {sz}" if sz and i == 0 else None))
                a.plot([i + off - 0.15, i + off + 0.15], [np.median(L[m])] * 2, color=col, lw=2)
        a.set_xticks(range(5), ["exact\noptimum", "5", "10", "15", "20"])
        a.set(title=f"window 5: {names[g]}\nN = 5000", xlabel="epochs (dots: 400 nodes each; bar: median)", ylabel="length (balanced split)")
        if g == "block":
            a.legend(fontsize=7, markerscale=4)
    for a, g in zip(ax[1, 2:], TRIO):
        z = G[g]
        for E in EPOCHS:
            a.plot(*binned(z, z[f"E{E}_r"][-1] * z["E5_opt_length"]), "-", marker=EMARK[E], ms=4, color=ECOL[E], lw=1.5)
        a.plot(*binned(z, z["E5_opt_length"]), "k--", lw=1.5)
        a.set(xscale="log", title=f"window 5: {names[g]}\nN = 5000", xlabel="degree", ylabel="length (balanced split)")
    fig.suptitle("A. Trained length vs degree after 5-20 epochs (5-seed medians); dashed = that graph's exact optimum")
    fig.savefig(IN / "fig_A_shapes.png", dpi=150)
    # B: clock collapse
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for row, a_ in enumerate(("c", "lam")):
        C = R[a_]["curves"]
        for (s, E), cv in C.items():
            for x, r in cv.values():
                ax[row, 0].plot(x, r, color=WCOL[s], lw=0.8, alpha=0.7)
        ax[row, 0].plot(*R[a_]["ref"], "k-", lw=2, label="pooled curve")
        for s in WINDOWS:
            ax[row, 0].plot([], [], color=WCOL[s], label=f"window {WINDOWS[s]}")
        ax[row, 0].legend(fontsize=7)
        for s in ("defaults",):
            for E in EPOCHS:
                for x, r in C[s, E].values():
                    ax[row, 1].plot(x, r, color=ECOL[E], lw=1)
                ax[row, 1].plot([], [], color=ECOL[E], label=f"{E} epochs")
        ax[row, 1].legend(fontsize=7)
        ax[row, 1].set_title("window 5 only, one line per degree bin")
        for g in MODELS:
            for E in EPOCHS:
                for x, r in curves(G[g], E, a_).values():
                    ax[row, 2].plot(x, r, color=GCOL[g], lw=0.8, alpha=0.7)
            ax[row, 2].plot([], [], color=GCOL[g], label=g)
        ax[row, 2].plot(*R[a_]["ref"], "k-", lw=2, label="BlogCatalog pooled")
        ax[row, 2].legend(fontsize=7)
        ax[row, 2].set_title("model graphs (window 5)")
        lab = "log total nudging  c" if a_ == "c" else "log (per-pair curvature x nudging)  lam c"
        for a in ax[row]:
            a.set(xlabel=lab, ylabel="fraction of optimal length reached")
            a.axhline(1, color="k", lw=0.6)
        v = R[a_]
        ax[row, 0].set_title(f"all BlogCatalog runs; worst gap same bin {v['same_bin_any_runs']:.2f}, to one curve {v['one_curve_all']:.2f}")
    fig.suptitle(f"B. Does fraction reached depend only on the clock? (each line = one degree bin of one run; {CLOCK_NOTE})")
    fig.savefig(IN / "fig_B_clock.png", dpi=150)
    # C: prediction
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for a, a_ in zip(ax, ("c", "lam")):
        C, fit = R[a_]["curves"], R[a_]["fit"]
        for (s, E), cv in C.items():
            if s in ("defaults", "w7") and E != 20:
                continue
            for x, r in cv.values():
                inside = (x >= fit[0].min()) & (x <= fit[0].max())
                a.plot(np.interp(x[inside], *fit), r[inside], ".", ms=2, color=WCOL[s], alpha=0.5)
        for s in WINDOWS:
            a.plot([], [], "o", color=WCOL[s], label=f"window {WINDOWS[s]}")
        a.plot([0, 1.2], [0, 1.2], "k-", lw=0.8)
        a.fill_between([0, 1.2], [-TOL, 1.2 - TOL], [TOL, 1.2 + TOL], color="k", alpha=0.08, label="+-0.05")
        a.set(xlabel="predicted fraction (curve fitted on windows 5, 7 at 5-15 epochs)", ylabel="actual fraction",
              title=f"axis {'c' if a_ == 'c' else 'lam c'}: worst error {max(v['max_error_inside_fit_range'] for v in R[a_]['prediction'].values()):.2f}")
        a.legend(fontsize=7)
    fig.suptitle("C. Held-out prediction: windows 3 and 10 (all epochs) and 20 epochs (all windows); points inside the fitted clock range")
    fig.savefig(IN / "fig_C_prediction.png", dpi=150)
    # D: model-graph optima
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    ax[0].hist(G["rrg"]["E5_opt_length"], 60, color=GCOL["rrg"])
    ax[0].set(title=f"random regular: optimal length, spread p95/p5-1 = {rules['rule3_rrg']['spread']:.3f}", xlabel="optimal length", ylabel="nodes")
    for sz, col in ((250, "#2a78d6"), (2000, "#eb6834")):
        ax[1].hist(G["block"]["E5_opt_length"][bs == sz], 60, alpha=0.7, color=col, label=f"blocks of {sz} (KL median {G['block']['frozen.json']['kl_median_by_block_size'][str(sz)]:.2f})")
    ax[1].set(title="block model (degree ~20 everywhere)", xlabel="optimal length", ylabel="nodes")
    ax[1].legend(fontsize=7)
    t = rules["rule5_trio"]
    for g in TRIO:
        ax[2].plot(t["bins"], t["opt_length"][g], "o-", color=GCOL[g], label=f"{g}: optimal length")
    ax2 = ax[2].twinx()
    for g in TRIO:
        ax2.plot(t["bins"], t["kl"][g], "x--", color=GCOL[g], alpha=0.6)
    ax2.set_ylabel("specificity KL_q (dashed, frozen before solving)")
    ax[2].set(xscale="log", xlabel="degree", ylabel="optimal length (solid)", title=f"same degree sequence rewired: order matches in {t['share']:.0%} of bins")
    ax[2].legend(fontsize=7)
    fig.suptitle("D. Where: the exact optimum on model graphs")
    fig.savefig(IN / "fig_D_optima.png", dpi=150)
    # E: departure
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True, sharey=True)
    for a, g in zip(ax, TRIO):
        for E in EPOCHS:
            a.plot(*(lambda d, y: (d, 1 - y))(*binned(G[g], G[g][f"E{E}_r"][-1])), marker=EMARK[E], color=ECOL[E], label=f"{E} epochs")
        a.axhline(0, color="k", lw=0.6)
        a.set(xscale="log", xlabel="degree", title=g)
    ax[0].set_ylabel("shortfall  1 - fraction reached")
    ax[0].legend(fontsize=7)
    fig.suptitle("E. Departure: shortfall at the end of training, by degree")
    fig.savefig(IN / "fig_E_departure.png", dpi=150)
    print(json.dumps({k: v for k, v in rules.items() if k.startswith(("rule", "clock"))}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
