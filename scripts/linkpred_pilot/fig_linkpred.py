"""Draft paper figure (link prediction): (a) Gensim vs optimal norms, (b) link-prediction AUCs against baselines.

(a) Per degree bin of split 0's training graph (log-spaced, 4 per decade, >= 10 nodes): median balanced norm of the
    Gensim-default vectors (seeds 0-4) / median balanced norm of the optimum (start 0). Line = median over seeds, band =
    min-max over seeds. Cora's split 0 optimum is not finished: until it is, its line is the full graph (seed 0 only,
    results/linkpred_pilot/subelj-cora-cora/normal_s0.npz and defaults/opt_s0.npz), drawn dashed.
(b) Per graph, AUC-ROC on degree-corrected negatives (score.py, auc.json), bars from AUC 0.5: preferential attachment,
    common neighbours (mean over splits), Gensim (mean over seeds and splits), optimum (start 0, mean over splits);
    solid = u.v, hatched = cosine. No error bars (per-split values in auc.json). Graphs without auc.json: "pending".
Inputs: results/linkpred_pilot/NAME/{auc.json, split0/{graph.npz, defaults/normal_s*.npz, defaults/opt_s0.npz}}.
Output: results/linkpred_pilot/fig_linkpred.{pdf,png}.
Run: python scripts/linkpred_pilot/fig_linkpred.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import SEEDS, balanced_center  # noqa: E402

R = Path(__file__).resolve().parents[2] / "results/linkpred_pilot"
GRAPHS = {"subelj-cora-cora": "Cora", "wiki-Vote": "wiki-Vote", "ca-AstroPh": "ca-AstroPh",
          "BlogCatalog-1202": "BlogCatalog$^\\dagger$"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"  # as scripts/step0/figure_paper.py (Figs. 1-2)
# (score key, colour, hatch): PA, CN, then Gensim and optimum for u.v (solid) and cosine (hatched)
BARS = [("PA", "#BBBBBB", ""), ("CN", "#666666", ""), ("trained_s", "#E69F00", ""), ("optimum_s0", "#0072B2", ""),
        ("trained_cos_s", "#E69F00", "////"), ("optimum_cos_s0", "#0072B2", "////")]
# Okabe-Ito colours (colour-blind safe), each series also has its own marker
GRAPH_STYLE = [("#009E73", "o"), ("#CC79A7", "s"), ("#000000", "^"), ("#56B4E9", "D")]


def bin_ratio(k: np.ndarray, trained: list[np.ndarray], opt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = 10 ** np.arange(np.floor(np.log10(k.min()) * 4) / 4, np.log10(k.max()) + 0.25, 0.25)
    idx = np.digitize(k, e)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
    x = np.array([np.exp(np.log(k[idx == b]).mean()) for b in bins])
    om = np.array([np.median(opt[idx == b]) for b in bins])
    return x, np.array([[np.median(t[idx == b]) for b in bins] for t in trained]) / om


def norms(name: str) -> tuple[np.ndarray, np.ndarray, bool]:
    d = R / name / "split0"
    if (d / "defaults/opt_s0.npz").exists():
        k = np.asarray(sp.load_npz(d / "graph.npz").sum(1)).ravel()
        tr = [np.linalg.norm(balanced_center(z["U"], z["V"]), axis=1)
              for z in (np.load(d / f"defaults/normal_s{s}.npz") for s in SEEDS)]
        z = np.load(d / "defaults/opt_s0.npz")
        return *bin_ratio(k, tr, np.linalg.norm(balanced_center(z["U"], z["V"]), axis=1)), False
    t = np.load(R / name / "normal_s0.npz")
    kept = t["kept"]
    opt = np.linalg.norm(np.load(R / name / "defaults/opt_s0.npz")["U"], axis=1)
    return *bin_ratio(t["degree"][kept], [t["norm_balanced"][kept]], opt[kept]), True


def style(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.17, 1.04, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    ax.grid(True, which="major", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
                         "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.minor.width": 0.4, "axes.edgecolor": MUTED, "pdf.fonttype": 42, "text.color": INK,
                         "hatch.linewidth": 0.6})
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.2), constrained_layout=True)
    for (name, lab), (col, mk) in zip(GRAPHS.items(), GRAPH_STYLE):
        x, r, full = norms(name)
        a.fill_between(x, r.min(0), r.max(0), color=col, alpha=0.25, lw=0)
        a.plot(x, np.median(r, 0), "--" if full else "-", color=col, lw=1.0, marker=mk, ms=3,
               label=lab + (" (full graph, pending)" if full else ""))
    a.axhline(1, color=MUTED, lw=0.6, ls=":")
    a.set_xscale("log")
    a.set_xlabel("degree")
    a.set_ylabel("Gensim / optimum norm")
    a.legend(frameon=False, loc="lower right", handlelength=2.2)
    style(a, "a")

    w = 0.13
    for g, (name, lab) in enumerate(GRAPHS.items()):
        f = R / name / "auc.json"
        if not f.exists():
            b.text(g, 0.75, "pending", ha="center", va="center", fontsize=6.5, color=MUTED, rotation=90)
            continue
        res = list(json.load(open(f)).values())
        for n, (key, col, hatch) in enumerate(BARS):
            v = np.mean([np.mean([s["auc"][f"{key}{sd}"] for sd in SEEDS]) if key.endswith("_s") else s["auc"][key]
                         for s in res])
            b.bar(g + (n - 2.5) * w, v - 0.5, w, bottom=0.5, color="white" if hatch else col, edgecolor=col,
                  hatch=hatch, lw=0.7)
    b.set_xticks(range(len(GRAPHS)), list(GRAPHS.values()))
    b.set_xlim(-0.5, len(GRAPHS) - 0.5)
    b.set_ylim(0.5, 1.0)
    b.set_ylabel("AUC-ROC")
    keys = [Patch(color=c) for c in ("#BBBBBB", "#666666", "#E69F00", "#0072B2")]
    keys += [tuple(Patch(facecolor="white" if h else c, edgecolor=c, hatch=h) for c in ("#E69F00", "#0072B2"))
             for h in ("", "////")]
    b.legend(keys, ["PA", "CN", "Gensim", "optimum", "u·v", "cosine"], handler_map={tuple: HandlerTuple(ndivide=None)},
             frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.2,
             columnspacing=0.9, handletextpad=0.4)
    style(b, "b")
    for ext in ("pdf", "png"):
        fig.savefig(R / f"fig_linkpred.{ext}", dpi=300)


if __name__ == "__main__":
    main()
