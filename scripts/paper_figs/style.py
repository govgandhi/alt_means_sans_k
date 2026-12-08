"""Shared style for the paper figures (paper/current) (Figs. 1-3): one palette, one font set, one set of sizes.

Colour encodes one thing per figure and is never the only cue (markers, line styles or hatching carry identity too).
Palette: Okabe-Ito, checked with the dataviz skill's validate_palette.js on 2026-12-07:
  SETTINGS (3 hues): all checks pass, worst CVD dE 11.0.
  NETWORKS (6 hues, all pairs): worst CVD dE 7.6 (floor band), so every network also has its own marker and a
  direct label; three hues are below 3:1 contrast on white, so lines are drawn at 1.2 pt with markers.
Sizes: PRE column 3.4 in, page 7.0 in; text 7.5 pt (labels), 6.5 pt (ticks), 6.3 pt (legends); panel letters 8.5 pt bold.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLUMN, PAGE = 3.4, 7.0
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OPTIMUM = INK  # the exact optimum is black in every figure
SETTINGS = {"A": "#0072B2", "B": "#D55E00", "SW": "#009E73"}  # Gensim defaults, Murray et al., Schakel & Wilson
SETTING_LABELS = {"A": "Gensim defaults", "B": "Murray et al. settings", "SW": "Schakel & Wilson settings"}
SETTING_MARKERS = {"A": "o", "B": "s", "SW": "^"}
NETWORK_COLORS = ["#0072B2", "#E69F00", "#CC79A7", "#56B4E9", "#D55E00", "#009E73"]  # fixed order, never cycled;
# Cora (4th) avoids the Schakel & Wilson green because Cora also appears in Fig. 1(a)
NETWORK_MARKERS = ["o", "s", "^", "D", "v", "P"]
MIN_PER_BIN, THIN_BIN = 10, 30  # bins need >= 10 nodes; fewer than 30 -> hollow marker
MS, LW = 2.8, 1.1


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
        "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.3, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.edgecolor": MUTED, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6, "legend.frameon": False,
    })


def panel(ax, letter: str, title: str = "") -> None:
    ax.text(-0.02, 1.03, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right",
            va="bottom")
    if title:
        ax.set_title(title, loc="left", pad=3)
    ax.grid(True, which="major", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def log_bins(x: np.ndarray) -> np.ndarray:
    lo, hi = np.floor(np.log10(x.min()) * 4) / 4, np.ceil(np.log10(x.max()) * 4) / 4
    return 10 ** np.arange(lo, hi + 0.25, 0.25)


def binned(x: np.ndarray, y: np.ndarray, stat=np.median, edges: np.ndarray | None = None):
    """4 log bins per decade, >= MIN_PER_BIN nodes. Returns bin x (mean log), stat of y, count."""
    edges = log_bins(x) if edges is None else edges
    idx = np.digitize(x, edges)
    groups = [idx == b for b in np.unique(idx) if (idx == b).sum() >= MIN_PER_BIN]
    return (np.array([np.exp(np.log(x[g]).mean()) for g in groups]), np.array([stat(y[g]) for g in groups]),
            np.array([g.sum() for g in groups]))


def series(ax, x, y, n, color, marker, err=None, ls="-", label=None, hollow_all=False, zorder=3) -> None:
    """Line + markers; bins with < THIN_BIN nodes (or all, if hollow_all) get hollow markers."""
    ax.plot(x, y, ls=ls, color=color, lw=LW, zorder=zorder)
    if err is not None:
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor=color, elinewidth=0.6, capsize=1.2, capthick=0.6,
                    zorder=zorder)
    thin = np.ones_like(n, bool) if hollow_all else n < THIN_BIN
    ax.plot(x[~thin], y[~thin], marker, color=color, ms=MS, ls="none", zorder=zorder + 0.1)
    ax.plot(x[thin], y[thin], marker, mfc="white", mec=color, mew=0.7, ms=MS, ls="none", zorder=zorder + 0.1)
    if label:
        ax.plot([], [], ls=ls, color=color, lw=LW, marker=marker, ms=MS, label=label)


def balanced_center(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Balanced centre factor of U V^T (Appendix B of the draft): QR of each factor, SVD of the d x d core."""
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s)
