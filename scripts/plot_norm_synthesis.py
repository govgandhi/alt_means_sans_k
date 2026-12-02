"""Plot the matched training and context comparisons. Optionally embed the SVGs in the explainer."""

import argparse
import base64
import json
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_norm_synthesis import ROOT, branch_data


TEAL = "#006c67"
ORANGE = "#ae431e"
GRAY = "#596674"
OUTPUT = ROOT / "results/norm_synthesis"


def axes(ylabel, mobile):
    size = (4.0, 3.25) if mobile else (6.9, 3.85)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8fa09e")
    ax.tick_params(length=3, color="#8fa09e")
    ax.grid(axis="y", which="major", color="#dfe8e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, labelpad=7)
    return fig, ax


def training_figure(experiment, mobile):
    fig, ax = axes("Balanced length / graph mean", mobile)
    bins = ["1–2", "3–4", "5–6", "7–9", "10–13", "14+"]
    for row, label, color, style, marker in (
        (experiment["gf_replica"], "Full gradient", GRAY, ":", "^"),
        (experiment["0.000625"]["gensim"], "Small step", TEAL, "-", "o"),
        (experiment["0.025"]["gensim"], "Large step", ORANGE, "--", "s"),
    ):
        ax.plot(bins, row["profile"], label=label, color=color, ls=style,
                marker=marker, lw=2.5, ms=6)
    ax.set_xlabel("Degree of a node in the graph")
    ax.set_ylim(0.75, 1.42)
    ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    return fig


def walk_figure(verified, mobile):
    by_seed = defaultdict(dict)
    for r in verified["walk"]["n512"]:
        by_seed[r["kernel"], r["seed"]][r["degree"]] = r["raw_norm"]
    fig, ax = axes("Balanced length", mobile)
    for kernel, label, color, style in (
        ("geometric", "Follow the walk", TEAL, "-"),
        ("mixture", "Draw from the whole graph", ORANGE, "--"),
    ):
        runs = [row for (name, _), row in by_seed.items() if name == kernel]
        degrees = sorted(runs[0])
        assert len(runs) == 5 and all(sorted(row) == degrees for row in runs)
        values = np.array([[row[d] for d in degrees] for row in runs])
        mean = values.mean(axis=0)
        ax.fill_between(degrees, values.min(axis=0), values.max(axis=0),
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(degrees, mean, color=color, ls=style, lw=2.7, label=label)
        peak = mean.argmax()
        ax.scatter(degrees[peak], mean[peak], color=color, s=41, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    xticks = [2, 8, 32, 128, 511] if mobile else [2, 4, 8, 16, 32, 64, 128, 256, 511]
    yticks = [1.5, 2, 3, 4, 6, 10, 18]
    ax.set_xticks(xticks, labels=list(map(str, xticks)))
    ax.set_yticks(yticks, labels=list(map(str, yticks)))
    ax.minorticks_off()
    ax.set_ylim(1.3, 23)
    ax.set_xlabel("Common degree of all 512 nodes")
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    return fig


def embed_figures(page, images):
    before = page.read_text()
    html = before
    for name, svg in images.items():
        encoded = base64.b64encode(svg).decode("ascii")
        uri = "data:image/svg+xml;base64," + encoded
        pattern = fr'(data-figure="{name}" src(?:set)?=")[^"]*"'
        html, count = re.subn(pattern, r'\g<1>' + uri + '"', html)
        if count != 1:
            raise ValueError(f"Expected exactly one image for {name}")
    if html != before:
        if page.read_text() != before:
            raise RuntimeError(f"{page} changed during rendering")
        page.write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, help="Embed updated images in this local page")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 11, "text.color": "#263b3b",
                         "axes.labelcolor": "#263b3b", "xtick.color": "#263b3b",
                         "ytick.color": "#263b3b", "svg.fonttype": "none",
                         "svg.hashsalt": "embedding-norms"})
    verified = json.loads((OUTPUT / "verified.json").read_text())
    training = branch_data("results/norm_theory/t2.json")["0.0628"]
    images = {}
    for name, plot, data in (("training", training_figure, training), ("walk", walk_figure, verified)):
        for mobile in (False, True):
            fig = plot(data, mobile)
            buffer = BytesIO()
            fig.savefig(buffer, format="svg", facecolor="white", metadata={"Date": None})
            plt.close(fig)
            svg = buffer.getvalue()
            if not mobile:
                (OUTPUT / f"{name}.svg").write_bytes(svg)
            images[name + ("-mobile" if mobile else "")] = svg
    if args.page:
        embed_figures(args.page, images)


if __name__ == "__main__":
    main()
