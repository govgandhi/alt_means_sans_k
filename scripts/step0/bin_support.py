"""How many nodes stand behind each log-scale bin of the Fig. 1 curves? (Fig. S1)

Per-node scatter of the step-0 runs with three summaries on top:
  bin mean   quarter-decade bins as in figure_paper.py (>= 10 tokens), seed 0, 95%
             bootstrap interval over the bin's nodes; bins with fewer nodes are drawn
             hollow;
  group median: medians of consecutive groups of >= 51 nodes in frequency order, a group
             never splitting one value, so every point rests on at least 51 nodes
             however rare the high end is;
  counts     nodes per bin, one bar spanning each bin (fewer than 10 nodes in grey).
Bins are drawn as alternating bands in the scatter, so every dot sits in the band of the
bin mean it enters. For whole-number x (degrees, word counts) the edges sit halfway
between whole numbers, which keeps Fig. 1's bin membership; a quarter decade that
spans fewer than SPLIT whole numbers is split into one bin per value, so the low end
gets more bins, never fewer, and each of its bin means sits on its column of dots.
Falling-side test per run: among nodes above the peak bin, Spearman of length with
frequency; and the bootstrap probability that the top bin's mean is below the peak's.
y is what Fig. 1 plots: raw length / mean for text, BlogCatalog and the PNAS vectors;
balanced length, not normalized, for the expected BA graph.
Inputs: results/step0/runs/{text,blog,ba}_{A,B,SW}_s0.npz (all 5 seeds for the seed
check); PNAS factors and sizes (scripts/step0/fetch_data.py).
Output: results/step0/bin_support.{pdf,png}, results/step0/bin_support.json
Run: .venv/bin/python -I scripts/step0/bin_support.py
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_pnas import read_sizes  # noqa: E402
from figure_paper import COLORS, GRID, INK, MIN_PER_BIN, MUTED, edges_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/step0/runs"
PNAS = ROOT / "data/external/pnas_murray2023/extracted"
FACTORS = (
    PNAS
    / "derived/Derived/Embeddings/precedence/factors/d300_ws1_precedence_w2vfactors.csv"
)
SIZES = PNAS / "additional/Additional/2008-2019_inst_sizes.txt"
OUT = ROOT / "results/step0"
GROUP, BOOT, SEED = 51, 4000, 0
SPLIT = 4  # quarter decades spanning fewer whole numbers become one bin per value
BAND, DROPPED = "#f0efeb", "#cfcdc8"
NAMES = {
    "A": "Gensim defaults",
    "B": "PNAS settings",
    "SW": "Schakel & Wilson settings",
}
CORPORA = {
    "text": ("hep-th abstracts", "word frequency", "raw_norm", "raw length ÷ mean"),
    "blog": ("BlogCatalog", "node degree", "raw_norm", "raw length ÷ mean"),
    "ba": (
        "expected BA graph",
        "node degree",
        "balanced_norm",
        "balanced length",
    ),
}


def scaled(z, corpus, field):
    return z[field] / (1 if corpus == "ba" else z[field].mean())  # as in Fig. 1


def bin_edges(x):
    edges = edges_for(x)
    if not np.array_equal(x, np.round(x)):
        return edges
    # same membership as the quarter-decade edges: k is in [e0, e1) iff
    # ceil(e0) <= k < ceil(e1)
    snapped = np.unique(np.ceil(edges - 1e-9) - 0.5)
    out = [snapped[0]]
    for lo, hi in zip(snapped[:-1], snapped[1:]):
        out.extend(np.arange(lo + 1, hi + 0.5) if hi - lo < SPLIT else [hi])
    return np.array(out)


def bins(x, y, rng, min_n=MIN_PER_BIN):
    edges = bin_edges(x)
    idx = np.digitize(x, edges)
    rows = []
    for b in np.unique(idx):
        sel = idx == b
        v = y[sel]
        boot = rng.choice(v, size=(BOOT, len(v))).mean(1)
        rows.append(
            dict(
                index=int(b),
                lo=float(edges[b - 1]),
                hi=float(edges[b]) if b < len(edges) else float(x.max() * 1.05),
                x=float(np.exp(np.log(x[sel]).mean())),
                n=int(sel.sum()),
                kept=bool(sel.sum() >= min_n),
                mean=float(v.mean()),
                median=float(np.median(v)),
                sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                ci=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                boot=boot,
            )
        )
    return rows


def group_medians(x, y):
    """Medians of consecutive groups of >= GROUP nodes in frequency order. A group never
    splits nodes that share a value; the remainder at the top joins the last group."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    _, starts = np.unique(xs, return_index=True)
    bounds, start = [], 0
    for s in [*starts[1:], len(xs)]:
        if s - start >= GROUP:
            bounds.append((start, s))
            start = s
    if start < len(xs):
        bounds[-1] = (bounds[-1][0], len(xs))
    return (
        np.array([np.exp(np.log(xs[a:b]).mean()) for a, b in bounds]),
        np.array([np.median(ys[a:b]) for a, b in bounds]),
    )


def falling_side(x, y, rows):
    kept = [r for r in rows if r["kept"]]
    k = int(np.argmax([r["mean"] for r in kept]))
    peak, top = kept[k], kept[-1]
    out = dict(peak_x=peak["x"], peak_n=peak["n"], top_x=top["x"], top_n=top["n"])
    if k == len(kept) - 1:
        return out | dict(falls=False)
    above = x >= peak["hi"]
    rho = spearmanr(x[above], y[above])
    return out | dict(
        falls=True,
        nodes_above_peak=int(above.sum()),
        spearman_above_peak=float(rho.statistic),
        p_above_peak=float(rho.pvalue),
        p_top_below_peak=float(np.mean(top["boot"] < peak["boot"])),
        top_minus_peak=top["mean"] - peak["mean"],
    )


def seed_check(corpus, col, field):
    """Max |seed-0 bin mean - 5-seed bin mean| over kept bins (Fig. 1 averages 5)."""
    zs = [np.load(RUNS / f"{corpus}_{col}_s{s}.npz") for s in range(5)]
    edges = bin_edges(np.concatenate([z["x"] for z in zs]).astype(float))
    per = []
    for z in zs:
        y, idx = scaled(z, corpus, field), np.digitize(z["x"], edges)
        per.append({b: (y[idx == b].mean(), (idx == b).sum()) for b in np.unique(idx)})
    keep = [b for b in per[0] if all(b in p and p[b][1] >= MIN_PER_BIN for p in per)]
    m = np.array([[p[b][0] for b in keep] for p in per])
    return float(np.abs(m[0] - m.mean(0)).max()), float(m.std(0, ddof=1).max())


def panel(fig, spec, x, y, rows, color, title, xlabel, ylabel, stats):
    top, bottom = spec.subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06).subplots(
        sharex=True
    )
    for r in rows:
        if r["index"] % 2 == 0:
            top.axvspan(r["lo"], r["hi"], color=BAND, linewidth=0, zorder=0)
    top.scatter(x, y, s=0.5, color="#9a9994", alpha=0.3, linewidths=0, rasterized=True)
    thin = [r for r in rows if not r["kept"]]
    top.scatter(
        [r["x"] for r in thin],
        [r["mean"] for r in thin],
        s=7,
        facecolors="white",
        edgecolors=color,
        linewidths=0.7,
        zorder=3,
    )
    kept = [r for r in rows if r["kept"]]
    bx = np.array([r["x"] for r in kept])
    top.errorbar(
        bx,
        [r["mean"] for r in kept],
        yerr=np.abs(np.array([r["ci"] for r in kept]).T - [r["mean"] for r in kept]),
        color=color,
        marker="o",
        markersize=1.8,
        linewidth=0.9,
        elinewidth=0.7,
        capsize=1.2,
        zorder=3,
    )
    rx, ry = group_medians(x, y)
    top.plot(rx, ry, color=INK, linewidth=0.6, zorder=4)
    lo, hi = y.min(), y.max()  # no cut: the rare high-frequency points must all show
    pad = 0.04 * (hi - lo)
    top.set_ylim(lo - pad, hi + pad)
    top.set_title(title, loc="left", fontsize=6.5, pad=2)
    top.set_ylabel(ylabel)
    if stats.get("falls"):
        note = (
            f"above the peak bin: {stats['nodes_above_peak']} nodes, "
            f"rank corr. with frequency {stats['spearman_above_peak']:+.2f}\n"
            f"resamples with top bin not below peak bin: "
            f"{round((1 - stats['p_top_below_peak']) * BOOT)} of {BOOT}"
        )
    else:
        note = "no falling side: top bin is the highest"
    top.text(
        0.02, 0.97, note, transform=top.transAxes, va="top", fontsize=4.6, color=MUTED
    )
    for r in rows:
        bottom.bar(
            r["lo"],
            r["n"],
            width=r["hi"] - r["lo"],
            align="edge",
            color=color if r["kept"] else DROPPED,
            edgecolor="white",
            linewidth=0.4,
        )
    for i, r in enumerate(kept[-3:]):
        lift = 1.3 * (5 if i == 1 else 1)  # stagger so adjacent labels never touch
        bottom.text(r["x"], r["n"] * lift, str(r["n"]), ha="center", fontsize=4.6)
    bottom.set_yscale("log")
    bottom.set_ylim(0.7, max(r["n"] for r in rows) * 12)
    bottom.set_ylabel("nodes", fontsize=5.5)
    bottom.set_xlabel(xlabel)
    for ax in (top, bottom):
        ax.set_xscale("log")
        ax.grid(True, which="major", color=GRID, linewidth=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 5.5,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.5,
            "text.color": INK,
            "axes.labelsize": 5.5,
            "xtick.labelsize": 5,
            "ytick.labelsize": 5,
            "xtick.major.width": 0.4,
            "ytick.major.width": 0.4,
            "xtick.minor.width": 0.3,
            "pdf.fonttype": 42,
        }
    )
    rng = np.random.default_rng(SEED)
    fig = plt.figure(figsize=(7.0, 8.6))
    grid = fig.add_gridspec(4, 3, hspace=0.42, wspace=0.3)
    report = {}
    for r_i, (corpus, (cname, xlabel, field, ylabel)) in enumerate(CORPORA.items()):
        for c_i, col in enumerate(("A", "B", "SW")):
            z = np.load(RUNS / f"{corpus}_{col}_s{SEED}.npz")
            x, y = z["x"].astype(float), scaled(z, corpus, field)
            rows = bins(x, y, rng)
            stats = falling_side(x, y, rows)
            diff, seed_sd = seed_check(corpus, col, field)
            report[f"{corpus}_{col}"] = dict(
                nodes=len(x),
                bins=[{k: v for k, v in r.items() if k != "boot"} for r in rows],
                falling_side=stats,
                seed0_vs_5seed_max_abs_diff=diff,
                max_sd_across_seeds=seed_sd,
            )
            panel(
                fig, grid[r_i, c_i], x, y, rows, COLORS[col],
                f"{cname} · {NAMES[col]}", xlabel, ylabel, stats,
            )  # fmt: skip
    if FACTORS.exists() and SIZES.exists():
        sizes = read_sizes(SIZES)
        with FACTORS.open() as f:
            pairs = np.array(
                [
                    (sizes[r["cwts_org_no"]], float(r["l2norm"]))
                    for r in csv.DictReader(f)
                    if r["cwts_org_no"] in sizes and sizes[r["cwts_org_no"]] > 0
                ]
            )
        x, y = pairs[:, 0], pairs[:, 1] / pairs[:, 1].mean()
        rows = bins(x, y, rng)
        stats = falling_side(x, y, rows)
        report["pnas"] = dict(
            nodes=len(x),
            bins=[{k: v for k, v in r.items() if k != "boot"} for r in rows],
            falling_side=stats,
        )
        panel(
            fig, grid[3, 0], x, y, rows, COLORS["B"], "PNAS published vectors",
            "organization size (mean yearly authors)", "raw length ÷ mean", stats,
        )  # fmt: skip
    legend = fig.add_subplot(grid[3, 1:])
    legend.axis("off")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color="#9a9994", alpha=0.6, ms=2),
        plt.Line2D([], [], marker="s", ls="", color=BAND, ms=7),
        plt.Line2D([], [], marker="o", color="#52514e", lw=0.9, ms=1.8),
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#52514e", ms=3),
        plt.Line2D([], [], color=INK, lw=0.6),
    ]
    legend.legend(
        handles,
        [
            "one node or word (seed 0)",
            "one bin (bands alternate)",
            f"bin mean (≥ {MIN_PER_BIN} nodes), bar = 95% bootstrap interval\n"
            "(colour = training setting)",
            f"bin mean from < {MIN_PER_BIN} nodes; Fig. 1 omits these",
            f"median of each group of ≥ {GROUP} nodes in frequency order",
        ],
        loc="upper left",
        frameon=False,
        fontsize=6,
    )
    fig.savefig(OUT / "bin_support.pdf", dpi=400, bbox_inches="tight")
    fig.savefig(OUT / "bin_support.png", dpi=300, bbox_inches="tight")
    (OUT / "bin_support.json").write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        kept = [b for b in v["bins"] if b["kept"]]
        print(
            k,
            v["nodes"],
            "top-3 n:",
            [b["n"] for b in kept[-3:]],
            {
                a: (round(b, 4) if isinstance(b, float) else b)
                for a, b in v["falling_side"].items()
            },
            "seed diff" if "seed0_vs_5seed_max_abs_diff" in v else "",
            round(v.get("seed0_vs_5seed_max_abs_diff", 0), 4),
        )


if __name__ == "__main__":
    main()
