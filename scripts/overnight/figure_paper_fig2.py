"""Paper Fig. 2: on BlogCatalog, trained norms approach the exact optimum of Gensim's expected loss.

Columns: windows 3, 5, 7, 10 (Gensim defaults otherwise, fresh walks every epoch, 5 seeds).
Top row: balanced norm vs degree after 5, 10, 15, 20 epochs (light to dark) and the exact optimum (black).
Trained / optimal ratios per bin are written to fig2_numbers.json (not drawn).
Per seed and bin: median over nodes of the trained balanced length (r x optimal length, r from the run's
summary.npz). Points: mean over the 5 seeds; error bars: standard error over seeds (mostly smaller than markers). Bins: 4 log bins per decade of degree, >= 10 nodes, plotted at the mean log degree; bins with < 30 nodes
get hollow markers. Optimum: start 0 of the accepted solver starts (stats.json: start_bin_median_spread).
Input:  results/overnight/blog/fig2_seeds.npz (final r per seed, extracted on ash from
        runs/E{E}_s{seed}/summary.npz) and results/overnight/blog/{w3,defaults,w7,w10}/stats.json
Output: paper/drafts/GG_draft/figures/fig2_optimum_training.pdf, results/overnight/fig2_optimum_training.png
Run:    python -I scripts/overnight/figure_paper_fig2.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results/overnight/blog"
OUT_PDF = ROOT / "paper/drafts/GG_draft/figures/fig2_optimum_training.pdf"
OUT_PNG = ROOT / "results/overnight/fig2_optimum_training.png"
WINDOWS = {"w3": 3, "defaults": 5, "w7": 7, "w10": 10}
EPOCHS = (5, 10, 15, 20)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE = plt.cm.Blues(np.linspace(0.35, 0.95, len(EPOCHS)))  # Gensim-defaults hue of Fig. 1, light = fewer epochs
MIN_PER_BIN, THIN_BIN = 10, 30


def binned(deg: np.ndarray, y: np.ndarray):
    e = 10 ** np.arange(0, np.ceil(np.log10(deg.max()) * 4) / 4 + 0.25, 0.25)
    idx = np.digitize(deg, e)
    groups = [idx == b for b in np.unique(idx) if (idx == b).sum() >= MIN_PER_BIN]
    x = np.array([np.exp(np.log(deg[g]).mean()) for g in groups])
    return x, np.array([np.median(y[g]) for g in groups]), np.array([g.sum() for g in groups])


def draw(ax, x, y, n, color, marker, err=None, **kw):
    ax.plot(x, y, "-", color=color, lw=1.0, **kw)
    if err is not None:
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor=color, elinewidth=0.6, capsize=1.2, capthick=0.6)
    thin = n < THIN_BIN
    ax.plot(x[~thin], y[~thin], marker, color=color, ms=2.6, ls="none")
    ax.plot(x[thin], y[thin], marker, mfc="white", mec=color, mew=0.7, ms=2.6, ls="none")


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
                         "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.minor.width": 0.4, "axes.edgecolor": MUTED, "pdf.fonttype": 42, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True, constrained_layout=True)
    ax = ax[None, :]
    report = {}
    for j, (s, w) in enumerate(WINDOWS.items()):
        S = np.load(IN / "fig2_seeds.npz")
        stats = json.loads((IN / s / "stats.json").read_text())
        live = S[f"{s}_opt"] > 0
        deg, opt = S[f"{s}_degree"][live], S[f"{s}_opt"][live]
        top = ax[0, j]
        report[w] = {"start_spread": stats["start_bin_median_spread"], "epochs": {}}
        for E, c, m in zip(EPOCHS, BLUE, "oooo"):
            R = S[f"{s}_E{E}"][:, live].astype(float)
            per = np.array([binned(deg, r * opt)[1] for r in R])
            x, _, n = binned(deg, opt)
            mean, se = per.mean(0), per.std(0, ddof=1) / np.sqrt(len(per))
            draw(top, x, mean, n, c, m, err=se, label=f"{E} epochs")
            ratio = np.array([binned(deg, r)[1] for r in R]).mean(0)
            report[w]["epochs"][E] = dict(r_lowest_bin=float(ratio[0]), r_min=float(ratio.min()), r_max=float(ratio.max()),
                                          se_max=float(se.max()))
        xo, yo, _ = binned(deg, opt)
        top.plot(xo, yo, "-", color=INK, lw=1.8, zorder=5, label="exact optimum")
        report[w]["opt_lowest_bin"], report[w]["opt_highest_bin"] = float(yo[0]), float(yo[-1])
        top.set_title(f"window {w}", fontsize=7.5, pad=3)
        top.set_xlabel("node degree")
        for a in (top,):
            a.set_xscale("log")
            a.grid(True, color=GRID, lw=0.5)
            a.set_axisbelow(True)
        top.text(-0.02, 1.04, "(" + "abcd"[j] + ")", transform=top.transAxes, fontweight="bold", ha="right")
    ax[0, 0].set_ylabel("balanced norm")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=5, frameon=False, handlelength=1.6)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=600)
    (ROOT / "results/overnight/fig2_numbers.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
