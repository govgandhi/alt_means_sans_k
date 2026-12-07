"""T4: does the objective part's norm-degree shape depend on the gauge?

For each solver minimum (opt_s*.npz) the score matrix X = U V^T has SVD P S Q^T. Every split
U = P S^alpha G (G orthogonal) gives the same scores; alpha = 1/2 is the balanced gauge used in
fig_split. Row norms of P S^alpha are computed for alpha in ALPHAS, binned as Fig. 1 (4 log bins
per decade of degree, bins with >= 10 kept nodes), and the curve is tested for a monotone fall.
Pass rule (written before the run, 2026-12-02): report, per setting and alpha, whether every start's
bin means fall monotonically; the paper's "objective makes norms fall" claim is limited to the alphas
where they do. Also reported: the largest rise between adjacent bins, relative to the curve's mean.
The figure overlays the Gensim runs (normal, fresh) under the same alpha, in fig_split's style
(absolute norms, not normalized: within a panel all series share the alpha, so levels compare).
Inputs:  results/sampled_target/blog/SETTING/{setup,opt_s*,normal_s*,fresh_s*}.npz
Outputs: results/sampled_target/blog/gauge_sweep.json, gauge_sweep.npz (every per-node norm),
         gauge_sweep.pdf / .png
Run: .venv-toy/bin/python -I scripts/sampled_target/gauge_sweep.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402
from figure_blog import COLORS, COLUMN, INK, MARKERS, MUTED, TITLE, binned, series, style  # noqa: E402

O = blog.ROOT / "results/sampled_target/blog"
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def svd_factors(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return qu @ a, s


res, cache = {}, {}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "axes.edgecolor": MUTED, "pdf.fonttype": 42, "text.color": INK})
fig, axes = plt.subplots(len(ALPHAS), 3, figsize=(7.0, 9.0), sharex="col", constrained_layout=True)
for j, s in enumerate(COLUMN):
    z = np.load(O / s / "setup.npz")
    live = z["kappa"] > 0
    deg = z["degree"][live]
    norms = {}
    for f in sorted((O / s).glob("*_s*.npz")):
        kind = f.stem.split("_")[0]
        if kind not in ("opt", "normal", "fresh"):
            continue
        r = np.load(f)
        P, sv = svd_factors(r["U"][live].astype(np.float64), r["V"][live].astype(np.float64))
        for a in ALPHAS:
            y = np.linalg.norm(P * sv**a, axis=1)
            norms.setdefault((kind, a), []).append(y)
            cache[f"{s}__{f.stem}__a{a}"] = y
    res[s] = {}
    for i, a in enumerate(ALPHAS):
        opt = norms[("opt", a)]
        rises = [float((np.diff(m) / m.mean()).max()) for _, m, _, _ in (blog.bin_means(deg, y) for y in opt)]
        res[s][str(a)] = dict(starts=len(opt), monotone_fall_all_starts=bool(max(rises) <= 0), largest_rise_rel=max(rises))
        ax = axes[i, j]
        o = binned(deg, opt)
        ax.fill_between(o["x"], o["lo"], o["hi"], color=INK, alpha=0.25, linewidth=0)
        for kind, hollow, ls in (("fresh", True, "--"), ("normal", False, "-")):
            series(ax, binned(deg, norms[(kind, a)]), COLORS[COLUMN[s]], MARKERS[COLUMN[s]], hollow, band=not hollow, ls=ls)
        ax.plot(o["x"], o["m"], color=INK, lw=1.3, zorder=5)
        style(ax, "abcdefghijklmno"[3 * i + j], f"norm of $P S^{{{a:g}}}$ row" if j == 0 else None)
        ax.text(0.98, 0.04 if s in blog.CLAMP6 else 0.97, f"$\\alpha={a:g}$" + (" (balanced)" if a == 0.5 else ""),
                transform=ax.transAxes, ha="right", va="bottom" if s in blog.CLAMP6 else "top", fontsize=6.5, color=MUTED)
        if i == 0:
            ax.set_title(TITLE[s] + (" (provisional)" if s in blog.CLAMP6 else ""), fontsize=7.5, loc="left", pad=3)
    axes[-1, j].set_xlabel("node degree")
handles = [Line2D([], [], color=INK, lw=1.3, label="objective part (band: range over 5 solver starts)"),
           Line2D([], [], color=MUTED, marker="o", lw=1, label="normal Gensim runs (5 seeds)"),
           Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", ls="--", lw=1, label="fresh walks every epoch (5 seeds)")]
fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
fig.savefig(O / "gauge_sweep.pdf")
fig.savefig(O / "gauge_sweep.png", dpi=300)
np.savez(O / "gauge_sweep.npz", **cache)
(O / "gauge_sweep.json").write_text(json.dumps(res, indent=1))
for s, v in res.items():
    for a, r in v.items():
        print(f"{s:9s} alpha {a:5s} objective falls in all {r['starts']} starts: {r['monotone_fall_all_starts']!s:5s} largest rise {r['largest_rise_rel']:+.4f}")
