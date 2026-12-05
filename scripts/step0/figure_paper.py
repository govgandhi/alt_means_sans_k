"""Paper version of the step-0 figure (PRE double-column width, vector PDF).

Panels: (a) PNAS published vectors vs organization size; (b) hep-th abstracts; (c)
random walks on BlogCatalog; (d) walks on the expected graph of a Barabasi-Albert graph
(each token an independent draw in proportion to degree) with the exact theory line.
Series in (b)-(d): Gensim defaults, PNAS settings, Schakel & Wilson settings. y = norm /
mean norm of the run (raw) in (a)-(c). In (d), y = balanced-gauge norm, unnormalized,
against each setting's exact optimum level (identical balanced rows for every node; levels
from results/step0/theory_ba.json, written by theory.py --corpus ba). Raw norms are not
gauge-free (unused components can vary them at the optimum; issue #60), so (d) uses the
balanced norm, and its absolute level, which the theory fixes. Bins: 4 per decade; each point at the
mean log x of its tokens; per-seed bin means, then mean +/- SE over 5 seeds as error
bars (bins with >= 10 tokens in every seed). Binning: a shaded band per curve spans
the bin's middle 50% of tokens (per-seed quartiles, averaged over seeds; in (a), the
bin's own quartiles); bins with fewer than 30 tokens in some seed get hollow markers.
Markers carry identity as well as colour (palette validated for colour-blind
separation).
Inputs: results/step0/runs/*.npz, results/step0/theory_ba.json, PNAS factors table and
sizes file.
Run: python scripts/step0/figure_paper.py --runs results/step0/runs --anchor-factors ...
     --anchor-sizes ... --out results/step0/fig1_problem.pdf   (also writes a 600-dpi
     PNG)
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_pnas import read_sizes  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {
    "A": "#2a78d6",
    "B": "#eb6834",
    "SW": "#1baf7a",
}  # validated: CVD all-pairs dE 9.2
MARKERS = {
    "A": "o",
    "B": "s",
    "SW": "^",
    "published": "D",
}  # identity never by color alone
LABELS = {
    "A": "Gensim defaults",
    "B": "Murray et al. settings",
    "SW": "Schakel & Wilson settings",
}
MIN_PER_BIN = 10
THIN_BIN = 30  # bins with fewer tokens than this in some seed get hollow markers
THEORY = "theory: optimum of the objective, balanced gauge (one per setting)"
OPTIMUM = "exact optimum of Gensim's expected loss (one per setting)"
QIU = "Qiu et al. 2018: full-rank optimum, $M_{ij}=-\\log b$"


def edges_for(x: np.ndarray) -> np.ndarray:
    lo, hi = np.floor(np.log10(x.min()) * 4) / 4, np.ceil(np.log10(x.max()) * 4) / 4
    return 10 ** np.arange(lo, hi + 0.25, 0.25)


def curve(paths: list[Path], field: str = "raw_norm", normalize: bool = True):
    runs = [np.load(p) for p in paths]
    return binned([(r["x"], r[field] / (r[field].mean() if normalize else 1)) for r in runs])


def binned(values: list[tuple[np.ndarray, np.ndarray]]):
    edges = edges_for(np.concatenate([x for x, _ in values]))
    per_seed = []
    for x, y in values:
        idx = np.digitize(x, edges)
        per_seed.append(
            {
                b: (
                    y[idx == b].mean(),
                    (idx == b).sum(),
                    np.log(x[idx == b]).mean(),
                    *np.percentile(y[idx == b], [25, 75]),
                )
                for b in np.unique(idx)
            }
        )
    keep = sorted(
        b
        for b in per_seed[0]
        if all(b in s and s[b][1] >= MIN_PER_BIN for s in per_seed)
    )
    stats = np.array([[s[b] for b in keep] for s in per_seed])  # seed x bin x field
    m = stats[..., 0]
    return {
        "x": np.exp(stats[..., 2].mean(0)),  # mean log x in bin
        "m": m.mean(0),
        "se": m.std(0, ddof=1) / np.sqrt(len(m)),
        "q": stats[..., 3:5].mean(0).T,
        "n": stats[..., 1].min(0),
    }


def spread(ax, c, color, marker):
    ax.fill_between(c["x"], *c["q"], color=color, alpha=0.13, linewidth=0)
    thin = c["n"] < THIN_BIN
    ax.plot(
        c["x"][thin],
        c["m"][thin],
        linestyle="none",
        marker=marker,
        markersize=2.6,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=0.7,
        zorder=4,
    )


def plot(ax, x, m, se, color, label, marker="o"):
    ax.errorbar(
        x,
        m,
        yerr=se,
        color=color,
        linewidth=1.1,
        marker=marker,
        markersize=2.6,
        elinewidth=0.7,
        capsize=1.4,
        capthick=0.6,
        label=label,
    )


def style(ax, letter, title, xlabel, ylabel="raw norm / mean"):
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=7.5, pad=3)
    ax.text(
        -0.17,
        1.04,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
    )
    ax.grid(True, which="major", color=GRID, linewidth=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    p = argparse.ArgumentParser()
    for name in ("runs", "anchor_factors", "anchor_sizes", "out"):
        p.add_argument(
            f"--{name.replace('_', '-')}", dest=name, type=Path, required=True
        )
    p.add_argument("--theory", type=Path, default=Path("results/step0/theory_ba.json"))
    p.add_argument("--optimum", type=Path, help="optimum_ba.json: draw Gensim-optimum curves and Qiu's line in (d)")
    a = p.parse_args()
    opt = json.loads(a.optimum.read_text()) if a.optimum else None
    theory = json.loads(a.theory.read_text())
    assert theory["corpus"] == "ba", "theory line must match the ba corpus (#59)"
    levels = {k: theory[k]["level_mean"] for k in COLORS}
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.3,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.minor.width": 0.4,
            "axes.edgecolor": MUTED,
            "pdf.fonttype": 42,
            "text.color": INK,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.5), constrained_layout=True)
    (a_ax, b_ax), (c_ax, d_ax) = axes

    sizes = read_sizes(a.anchor_sizes)
    with a.anchor_factors.open() as f:
        pairs = np.array(
            [
                (sizes[r["cwts_org_no"]], float(r["l2norm"]))
                for r in csv.DictReader(f)
                if r["cwts_org_no"] in sizes
            ]
        )
    sx, sy = pairs[:, 0], pairs[:, 1] / pairs[:, 1].mean()
    edges = edges_for(sx)
    idx = np.digitize(sx, edges)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= MIN_PER_BIN]
    cx = np.array(
        [np.exp(np.log(sx[idx == b]).mean()) for b in bins]
    )  # mean log size in bin
    m = np.array([sy[idx == b].mean() for b in bins])
    se = np.array([sy[idx == b].std(ddof=1) / np.sqrt((idx == b).sum()) for b in bins])
    published = {
        "x": cx,
        "m": m,
        "q": np.array([np.percentile(sy[idx == b], [25, 75]) for b in bins]).T,
        "n": np.array([(idx == b).sum() for b in bins]),
    }
    spread(a_ax, published, COLORS["B"], MARKERS["published"])
    plot(
        a_ax, cx, m, se, COLORS["B"], "PNAS published vectors", MARKERS["published"]
    )  # trained with PNAS settings
    style(
        a_ax,
        "a",
        "Seen in published vectors (PNAS, Murray et al. 2023)",
        "organization size (mean yearly authors)",
    )

    for ax, corpus, letter, title, xlabel in (
        (
            b_ax,
            "text",
            "b",
            "Also in text: physics abstracts (Schakel & Wilson 2015)",
            "word frequency",
        ),
        (
            c_ax,
            "blog",
            "c",
            "Also in a real network (BlogCatalog, Tang & Liu 2009)",
            "node degree",
        ),
        (
            d_ax,
            "ba",
            "d",
            "Even where theory predicts equal norms (synthetic BA graph)",
            "node degree",
        ),
    ):
        if corpus == "ba" and opt:
            inset = ax.inset_axes([0.07, 0.5, 0.38, 0.36])
        for column in ("A", "B", "SW"):  # identity: legend text and marker shape
            ba = corpus == "ba"
            field = "balanced_norm" if ba else "raw_norm"
            paths = sorted(a.runs.glob(f"{corpus}_{column}_s*.npz"))
            c = curve(paths, field, not ba)
            color, marker = COLORS[column], MARKERS[column]
            spread(ax, c, color, marker)
            plot(ax, c["x"], c["m"], c["se"], color, LABELS[column], marker)
            if ba and opt:
                o = binned([(np.array(r["degree"]), np.array(r["norm"]["gensim"]))
                            for r in opt["settings"][column]["runs"]])
                for target in (ax, inset):
                    target.plot(o["x"], o["m"], color=color, linestyle=":", linewidth=1.3)
            elif ba:
                ax.axhline(levels[column], color=COLORS[column], linestyle=":", linewidth=1.1)
        if corpus == "ba" and opt:
            for target in (ax, inset):
                target.axhline(opt["qiu_level"], color=INK, linestyle="--", linewidth=0.8, dashes=(4, 2))
            inset.set_xscale("log")
            ax.set_xscale("log")
            inset.set_xlim(ax.get_xlim())
            inset.set_ylim(1.25, 1.315)
            inset.set_title("optima, zoomed", fontsize=6, pad=1.5)
            inset.tick_params(labelsize=5, length=2)
            inset.yaxis.tick_right()
            inset.set_xticklabels([], minor=True)
            inset.grid(True, which="major", color=GRID, linewidth=0.3)
            ax.indicate_inset_zoom(inset, edgecolor=MUTED, linewidth=0.5)
        ylabel = "balanced norm" if corpus == "ba" else "raw norm / mean"
        style(ax, letter, title, xlabel, ylabel)
    handles = [
        plt.Line2D(
            [], [], color=COLORS[c], lw=1.1, marker=MARKERS[c], ms=2.6, label=LABELS[c]
        )
        for c in ("A", "B")
    ]
    handles += [
        plt.Line2D(
            [],
            [],
            color=COLORS["SW"],
            lw=1.1,
            marker=MARKERS["SW"],
            ms=2.6,
            label=LABELS["SW"],
        ),
        plt.Line2D([], [], color=MUTED, lw=1.1, ls=":", label=OPTIMUM if opt else THEORY),
        *([plt.Line2D([], [], color=INK, lw=0.8, ls="--", dashes=(4, 2), label=QIU)] if opt else []),
        matplotlib.patches.Patch(
            color=MUTED,
            alpha=0.25,
            linewidth=0,
            label="middle 50% of nodes or words in each bin",
        ),
        plt.Line2D(
            [],
            [],
            color=MUTED,
            linestyle="none",
            marker="o",
            ms=2.6,
            mfc="white",
            mew=0.7,
            label=f"bin with < {THIN_BIN} nodes or words",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        handlelength=1.8,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(a.out.with_suffix(".png"), dpi=600)
    print(f"saved {a.out} and {a.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
