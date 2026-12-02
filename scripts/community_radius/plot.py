"""Draw the community-recovery figure from graph-paired results."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


OUT = Path(__file__).resolve().parents[2] / "results/community_radius"
TEAL, RUST, INK, RULE = "#00746d", "#aa502c", "#203838", "#d8dfdb"
CELL = "n1024_c5_z1.25"


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#9aa9a2", "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlepad": 13,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
        "legend.fontsize": 8.8, "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


def example(ax, check):
    m = check["m"]
    r = np.linspace(1, 10, 300)
    ax.plot(r, (m-1)/m*(r-1)**2, color=TEAL, lw=2.3, label="Planted communities")
    ax.axhline(4*m*(m-1)/(2*m-1), color=RUST, lw=2.1, ls="--", label="Hub alone")
    threshold = check["threshold"]
    ax.axvline(threshold, color="#596a66", ls=":", lw=1.2)
    ax.text(threshold+.12, 73, f"Threshold {threshold:.2f}", fontsize=9, va="top")
    ax.set(xlabel="Length of the single hub", ylabel="Within-cluster squared error",
           xlim=(1, 10), ylim=(0, 78), xticks=[1, 2, 4, 6, 8, 10])
    ax.legend(loc="upper left")
    ax.set_title("A   Two perfect rays can still be misclustered")


def swap_table(ax, summary):
    cmap = LinearSegmentedColormap.from_list("score", ["#fbfcfa", "#358a80"])
    comparisons = [
        ("bridge_penalty", ("Plain", "Penalized")),
        ("linearized_gensim", ("Spectral", "Gensim")),
    ]
    for group, (key, donors) in enumerate(comparisons):
        data = summary[key+"/10/end/native"][CELL]
        scores = [[data["plain"][0], data["forward_score"][0]],
                  [data["reverse_score"][0], data["treated"][0]]]
        y_start = 3.05*(1-group)
        for col, donor in enumerate(donors):
            ax.text(col, y_start+1.83, donor+" length", ha="center", va="center", fontsize=9.6)
        for row, donor in enumerate(donors):
            y = y_start + 1-row
            ax.text(-.57, y, donor+" direction", ha="right", va="center", fontsize=9.6)
            for col, value in enumerate(scores[row]):
                ax.add_patch(Rectangle((col-.48, y-.45), .96, .9, facecolor=cmap(value), edgecolor=RULE))
                label = "<0.001" if 0 <= value < .0005 else f"{value:.3f}"
                ax.text(col, y, label, ha="center", va="center", weight="bold", fontsize=14)
    ax.set(xlim=(-1.75, 1.54), ylim=(-.55, 5.13))
    ax.set_axis_off()


def estimate(ax, y, triple, color, marker, label=None):
    mean, low, high = triple
    ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt=marker, color=color,
                ms=5.3, capsize=2.6, elinewidth=1.25, label=label, zorder=3)


def contrasts(ax, summary):
    rows = [
        ("32 pairs/node\nfixed negatives", "penalty/10/32/native", "primary"),
        ("32 pairs/node\nexpected negatives", "expected/10/32/native", "primary"),
        ("Full corpus\npenalty vs. plain", "bridge_penalty/10/end/native", CELL),
        ("Full corpus\nGensim vs. plain", "bridge_gensim/10/end/native", CELL),
        ("Gensim\nlarge vs. small steps", "gensim/10/end/native", "primary"),
    ]
    ax.axvspan(-.02, .02, color="#f0f3f0")
    ax.axvline(0, color="#61746a", lw=1, zorder=1)
    for i, (_, key, cell) in enumerate(rows):
        data = summary[key][cell]
        estimate(ax, i-.14, data["total"], INK, "s", "Whole fit" if i==0 else None)
        estimate(ax, i+.14, data["radial"], TEAL, "o", "Lengths alone" if i==0 else None)
    ax.set_yticks(np.arange(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_ylim(len(rows)-.55, -.52)
    ax.margins(x=.1)
    ax.set_xlabel("Change in community recovery")
    ax.set_title("C   What transfers between SGNS fits?")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.26), ncol=2, borderaxespad=0)


def direct_intervention(ax, summary):
    for group, color, shape, delta, label in [
            ("hubs", TEAL, "o", -.012, "Highest-degree tenth"),
            ("random", RUST, "s", .012, "Random tenth")]:
        series = summary["dose/native/"+group]["primary"]
        ids = sorted(series, key=float)
        x = np.asarray([float(k) for k in ids])
        mean, low, high = np.asarray([series[k] for k in ids]).T
        ax.errorbar(x+delta, mean, yerr=[mean-low, high-mean], fmt=shape+"-", color=color,
                    ms=5, lw=1.25, capsize=2.8, label=label, zorder=2)
    ax.axhline(0, color="#61746a", lw=1, zorder=1)
    ax.set(xlabel="Length multiplier on selected nodes", ylabel="Change in community recovery",
           xticks=[.5, .75, 1, 1.5, 2], xticklabels=["0.5", "0.75", "1", "1.5", "2"])
    ax.legend(loc="lower left")
    ax.set_title("D   Change lengths by hand in native Gensim")


def main():
    style()
    summary = json.loads((OUT/"summary.json").read_text())
    toy = json.loads((OUT/"checks.json").read_text())["toy"]
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.3))
    fig.subplots_adjust(left=.155, right=.975, top=.945, bottom=.15, wspace=.46, hspace=.67)
    example(ax[0,0], toy)
    swap_table(ax[0,1], summary)
    ax[0,1].set_title("B   Exchange lengths on the same 20 graphs")
    contrasts(ax[1,0], summary)
    direct_intervention(ax[1,1], summary)
    fig.text(.032, -.004,
             "A uses 12 nodes per community. In B, spectral denotes the balanced rank-64 linearized node2vec matrix. Recovery is chance-adjusted\n"
             "element-centric similarity (1 = perfect). In C and D, bars show paired 95% bootstrap intervals over graphs. The full-corpus tests use 20 graphs,\n"
             "the other tests use 40. Shading in C marks the prespecified practical difference of ±0.02.",
             fontsize=8.4, va="top", linespacing=1.45, color="#405855")
    for extension in ("pdf", "png"):
        fig.savefig(OUT/f"recovery.{extension}", dpi=180, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 2.65))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    swap_table(ax, summary)
    fig.savefig(OUT/"length_swaps.png", dpi=180, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
