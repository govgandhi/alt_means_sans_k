"""Paper figure: BlogCatalog norm-degree curves split into objective part and training part.

Columns: the three Fig. 1 settings (Gensim defaults, PNAS, Schakel & Wilson), each in its Fig. 1
colour and marker. Rows:
  (a-c) Fig. 1(c)'s axis: raw norm of the center vector / mean over kept nodes. Normal Gensim runs
        (filled markers) and fresh-walk runs (hollow markers, dashed); grey line = Fig. 1(c)'s own
        curve (results/step0/runs/blog_*, degree-proportional walk starts; ours start 10 walks
        at every node, see blog.py).
  (d-f) Balanced-gauge norm, absolute: objective part (black; the exact minimum of Gensim's
        expected loss, band = range of bin means over solver starts) against the same runs.
  (g-i) Training part: per node, trained balanced norm minus objective-part balanced norm (mean
        over starts), then binned; band = middle 50% of nodes (normal runs), and the grey band
        the range over starts of the objective part (its own uncertainty). Zero = no training part.
Binning as Fig. 1: 4 log bins per decade of degree, points at the mean log degree of the bin,
mean +/- s.e. over the 5 seeds, bins with >= 10 nodes; hollow-in-white markers = < 30 nodes.
Nodes dropped by min_count are excluded everywhere.
Inputs:  results/sampled_target/blog/SETTING/{setup,opt_s*,normal_s*,fresh_s*}.npz, results/step0/runs
Outputs: results/sampled_target/blog/norms.npz (every per-node norm used, cached; rebuilt when a
         run file is newer), fig_split.pdf and fig_split.png (600 dpi) in the same folder.
Run: .venv-toy/bin/python -I scripts/sampled_target/figure_blog.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "step0"))
import blog  # noqa: E402
from figure_paper import COLORS, GRID, INK, MARKERS, MIN_PER_BIN, MUTED, THIN_BIN  # noqa: E402

O = blog.ROOT / "results/sampled_target/blog"
COLUMN = {"defaults": "A", "murray": "B", "sw": "SW"}
TITLE = {"defaults": "Gensim defaults", "murray": "PNAS settings", "sw": "Schakel & Wilson settings"}


def spec(s: str) -> str:
    c = blog.SETTINGS[s]
    win = f"window {c['window']}" + (" (shrinking)" if c["shrink_windows"] else " (fixed)")
    samp = "off" if c["sample"] == 0 else f"$10^{{{int(np.log10(c['sample']))}}}$"
    return (f"$d={c['vector_size']}$, {win}\nnegative exponent {c['ns_exponent']:g}, subsampling {samp}\n"
            f"min. count {c['min_count']}, {c['epochs']} epochs")


def load_norms() -> dict:
    cache = O / "norms.npz"
    files = sorted(f for s in COLUMN for f in (O / s).glob("*_s*.npz") if f.stem.split("_")[0] in ("opt", "normal", "fresh"))
    if cache.exists() and cache.stat().st_mtime > max(f.stat().st_mtime for f in files):
        z = np.load(cache)
        if set(z["keys"]) == {f"{f.parent.name}/{f.stem}" for f in files}:
            return ({f"{k}/{f}": z[f"{k}/{f}".replace("/", "__")] for k in z["keys"] for f in ("bal", "raw")}
                    | {f"{s}/degree": z[f"{s}__degree"] for s in COLUMN})
    out = {}
    for s in COLUMN:
        z = np.load(O / s / "setup.npz")
        live = z["kappa"] > 0
        out[f"{s}/degree"] = z["degree"][live]
        for f in sorted((O / s).glob("*_s*.npz")):
            if f.stem.split("_")[0] not in ("opt", "normal", "fresh"):
                continue
            r = np.load(f)
            U, V = r["U"][live].astype(np.float64), r["V"][live].astype(np.float64)
            out[f"{s}/{f.stem}/bal"] = blog.balanced(U, V)
            out[f"{s}/{f.stem}/raw"] = np.linalg.norm(U, axis=1)
            print("norms", s, f.stem, flush=True)
    keys = sorted({k.rsplit("/", 1)[0] for k in out if k.count("/") == 2})
    np.savez(cache, keys=np.array(keys), **{k.replace("/", "__"): v for k, v in out.items()})
    return out


def binned(x: np.ndarray, ys: list[np.ndarray]) -> dict:
    """Fig. 1 binning: per-seed bin means, mean +/- s.e. over seeds, per-seed quartiles averaged."""
    e = 10 ** np.arange(np.floor(np.log10(x.min()) * 4) / 4, np.ceil(np.log10(x.max()) * 4) / 4 + 0.25, 0.25)
    idx = np.digitize(x, e)
    keep = [b for b in np.unique(idx) if (idx == b).sum() >= MIN_PER_BIN]
    m = np.array([[y[idx == b].mean() for b in keep] for y in ys])
    return dict(x=np.array([np.exp(np.log(x[idx == b]).mean()) for b in keep]), m=m.mean(0),
                se=m.std(0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.zeros(len(keep)),
                lo=m.min(0), hi=m.max(0), n=np.array([(idx == b).sum() for b in keep]),
                q=np.array([[np.percentile(y[idx == b], [25, 75]) for b in keep] for y in ys]).mean(0).T)


def series(ax, c: dict, color: str, marker: str, hollow: bool = False, band: bool = True, ls: str = "-") -> None:
    if band:
        ax.fill_between(c["x"], *c["q"], color=color, alpha=0.13, linewidth=0)
    ax.errorbar(c["x"], c["m"], yerr=c["se"], color=color, linewidth=1.0, linestyle=ls, marker=marker, markersize=2.8,
                markerfacecolor="white" if hollow else color, markeredgecolor=color, markeredgewidth=0.7,
                elinewidth=0.7, capsize=1.3, capthick=0.6, zorder=3)
    thin = c["n"] < THIN_BIN
    if not hollow and thin.any():
        ax.plot(c["x"][thin], c["m"][thin], "none", marker=marker, markersize=2.8, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=0.7, zorder=4)


def style(ax, letter: str, ylabel: str | None) -> None:
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="right")


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
                         "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "axes.edgecolor": MUTED, "pdf.fonttype": 42, "text.color": INK})
    N = load_norms()
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.6), sharex="col", constrained_layout=True)

    for j, s in enumerate(COLUMN):
        col, mk, deg = COLORS[COLUMN[s]], MARKERS[COLUMN[s]], N[f"{s}/degree"]
        runs = lambda kind, f: [N[k] for k in sorted(N) if k.startswith(f"{s}/{kind}_s") and k.endswith(f"/{f}")]  # noqa: E731
        opt = runs("opt", "bal")
        ax = axes[0, j]
        fig1 = [np.load(p) for p in sorted((blog.ROOT / "results/step0/runs").glob(f"blog_{COLUMN[s]}_s*.npz"))]
        if fig1:
            ref = binned(np.concatenate([fig1[0]["x"]]), [r["raw_norm"] / r["raw_norm"].mean() for r in fig1[:1]])
            ax.plot(ref["x"], ref["m"], color=MUTED, lw=1.6, alpha=0.45, zorder=1)
        for kind, hollow, ls in (("fresh", True, "--"), ("normal", False, "-")):
            series(ax, binned(deg, [y / y.mean() for y in runs(kind, "raw")]), col, mk, hollow, band=not hollow, ls=ls)
        style(ax, "abc"[j], "raw norm / mean" if j == 0 else None)
        ax.set_title(f"{TITLE[s]}\n{spec(s)}", fontsize=7, loc="left", pad=3)

        ax = axes[1, j]
        o = binned(deg, opt)
        ax.fill_between(o["x"], o["lo"], o["hi"], color=INK, alpha=0.25, linewidth=0)
        ax.plot(o["x"], o["m"], color=INK, lw=1.3, zorder=5)
        for kind, hollow, ls in (("fresh", True, "--"), ("normal", False, "-")):
            series(ax, binned(deg, runs(kind, "bal")), col, mk, hollow, band=not hollow, ls=ls)
        style(ax, "def"[j], "balanced norm" if j == 0 else None)
        ax.text(0.98, 0.04 if s in blog.CLAMP6 else 0.97, f"{len(opt)} solver starts" + ("\nscores clamped to $\\pm 6$;\nminimum not unique: provisional" if s in blog.CLAMP6 else ""),
                transform=ax.transAxes, ha="right", va="bottom" if s in blog.CLAMP6 else "top", fontsize=6, color=MUTED)

        ax = axes[2, j]
        ref_node = np.mean(opt, axis=0)
        spread = binned(deg, [y - ref_node for y in opt])
        ax.fill_between(spread["x"], spread["lo"], spread["hi"], color=INK, alpha=0.25, linewidth=0)
        ax.axhline(0, color=INK, lw=0.9)
        for kind, hollow, ls in (("fresh", True, "--"), ("normal", False, "-")):
            series(ax, binned(deg, [y - ref_node for y in runs(kind, "bal")]), col, mk, hollow, band=not hollow, ls=ls)
        style(ax, "ghi"[j], "trained $-$ objective\n(balanced norm)" if j == 0 else None)
        ax.set_xlabel("node degree")
    handles = [Line2D([], [], color=MUTED, marker=None, lw=1.6, alpha=0.45, label="Fig. 1(c), seed 0 (degree-proportional starts)"),
               Line2D([], [], color=MUTED, marker="o", lw=1, label="normal Gensim runs (5 seeds)"),
               Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", ls="--", lw=1, label="fresh walks every epoch (5 seeds)"),
               Line2D([], [], color=INK, lw=1.3, label="objective part: exact minimum of the expected loss"),
               Patch(color=INK, alpha=0.25, label="range over solver starts"),
               Patch(color=MUTED, alpha=0.2, label="middle 50% of nodes (normal runs)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, handlelength=2.2, columnspacing=1.2)
    fig.savefig(O / "fig_split.pdf")
    fig.savefig(O / "fig_split.png", dpi=600)
    print("wrote", O / "fig_split.pdf")


if __name__ == "__main__":
    main()
