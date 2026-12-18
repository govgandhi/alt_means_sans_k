"""Fig. 2 (3 panels, page width): the two parts of the remainder.

(a) Expected BA graph of Fig. 1(c), the three settings, with a fresh corpus every epoch (results/step0/runs_fresh,
    scripts/step0/train_fresh.py); dotted = exact optimum per setting, dashed = Qiu et al.; y-range as the reused-corpus
    runs of Fig. 1(c). Per-seed bin means, mean +/- s.e. over 5 seeds.

(b) BlogCatalog, window 5 (Gensim defaults, fresh walks every epoch, 5 seeds): balanced norm against degree after
    5, 10, 15, 20 epochs (light to dark blue) and the exact optimum (black). Per seed and bin: median over nodes;
    points = mean over seeds, error bars = s.e. over seeds. Same data as the earlier 4-window figure
    (scripts/overnight/figure_paper_fig2.py), window 5 only.
(c) Trained / optimal balanced norm (ratio of bin medians) against degree on six networks, full graphs, Gensim
    defaults, one reused corpus of 10 walks x 80 tokens per node with uniform starts, 5 epochs; optimum = solver
    start 0. BlogCatalog: mean over 5 training seeds; the other networks: 1 seed. A network whose solver starts
    disagree by more than 0.5% in some degree-bin median (the acceptance rule) is drawn dashed with hollow markers.
Inputs: results/overnight/blog/fig2_seeds.npz; results/sampled_target/blog/defaults/{setup,normal_s*,opt_s*}.npz;
        results/linkpred_pilot/NAME/{normal_s0.npz, defaults/opt_s0.npz, defaults/opt_s1.npz}.
Output: paper/current/figures/fig2_real_networks.{pdf,png}; results/paper_figs/fig2_ratios.json
Run: .venv/bin/python scripts/paper_figs/fig2.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper_figs"))
import matplotlib.pyplot as plt  # noqa: E402
from style import (MS, SETTING_LS, INK, MUTED, NETWORK_COLORS, NETWORK_MARKERS, OPTIMUM, PAGE, SETTING_LABELS, SETTING_MARKERS,
                   SETTINGS, balanced_center, binned,  # noqa: E402
                   log_bins, panel, series, setup)

OUT = ROOT / "paper/current/figures/fig2_real_networks.pdf"
EPOCHS = (5, 10, 15, 20)
BLUES = plt.cm.Blues(np.linspace(0.4, 0.95, len(EPOCHS)))
PILOT = ROOT / "results/linkpred_pilot"
NETWORKS = {"BlogCatalog": None, "wiki-Vote": "wiki-Vote", "ca-AstroPh": "ca-AstroPh", "Cora": "subelj-cora-cora",
            "AS Internet": "as-22july06", "Bitcoin OTC": "bitcoinotc"}
ACCEPT = 0.005


def norms(U, V) -> np.ndarray:
    return np.linalg.norm(balanced_center(U, V), axis=1)


def network(name: str, folder: str | None):
    if folder is None:
        d = ROOT / "results/sampled_target/blog/defaults"
        k = np.load(d / "setup.npz")["degree"].astype(float)
        trained = [norms(*(np.load(d / f"normal_s{s}.npz")[f] for f in ("U", "V"))) for s in range(5)]
        opts = [norms(*(np.load(d / f"opt_s{s}.npz")[f] for f in ("U", "V"))) for s in range(5)]
        keep = opts[0] > 0
    else:
        t = np.load(PILOT / folder / "normal_s0.npz")
        keep = t["kept"].astype(bool)
        k = t["degree"].astype(float)
        trained = [t["norm_balanced"]]
        opts = [norms(*(np.load(PILOT / folder / f"defaults/opt_s{s}.npz")[f] for f in ("U", "V"))) for s in (0, 1)]
    k = k[keep]
    edges = log_bins(k)
    om = [binned(k, o[keep], edges=edges)[1] for o in opts]
    gap = float(max(np.max(np.abs(o / om[0] - 1)) for o in om[1:]))
    x, _, n = binned(k, opts[0][keep], edges=edges)
    ratio = np.mean([binned(k, t[keep], edges=edges)[1] for t in trained], 0) / om[0]
    return x, ratio, n, gap, len(trained)


def main() -> None:
    setup()
    fig, (e, a, b) = plt.subplots(1, 3, figsize=(PAGE, 2.6), constrained_layout=True)

    # (a) expected BA graph with fresh walks every epoch; y-range as Fig. 1(c) (the same runs with one reused corpus)
    from fig1 import seed_bins
    opt_ba = json.loads((ROOT / "results/step0/optimum_ba_uniform.json").read_text())
    lo, hi = [], []
    for col in SETTINGS:
        def curve(folder):
            runs = [np.load(f) for f in sorted((ROOT / folder).glob(f"ba_{col}_s*.npz"))]
            return seed_bins([(r["x"].astype(float), r["balanced_norm"]) for r in runs])
        x, m, se, n = curve("results/step0/runs_fresh")
        series(e, x, m, n, SETTINGS[col], SETTING_MARKERS[col], err=se, ls=SETTING_LS[col],
               label=SETTING_LABELS[col].replace(" settings", ""))
        ox, om, _, _ = seed_bins([(np.array(r["degree"], float), np.array(r["norm"]["gensim"]))
                                  for r in opt_ba["settings"][col]["runs"]])
        e.plot(ox, om, color=SETTINGS[col], ls=":", lw=1.3)
        reused = curve("results/step0/runs")
        lo.append(min(reused[1].min(), om.min()))
        hi.append(reused[1].max())
    e.axhline(opt_ba["qiu_level"], color=INK, ls="--", lw=0.8, dashes=(4, 2))
    e.plot([], [], color=MUTED, ls=":", lw=1.3, label="exact optimum")
    e.set_ylim(min(lo) - 0.05, max(hi) + 0.1)
    e.set_xscale("log")
    e.set_xlabel("node degree")
    e.set_ylabel("balanced norm")
    e.legend(loc="upper left", handlelength=1.6)
    panel(e, "a", "Expected graph, fresh walks")

    S = np.load(ROOT / "results/overnight/blog/fig2_seeds.npz")
    live = S["defaults_opt"] > 0
    deg, opt = S["defaults_degree"][live].astype(float), S["defaults_opt"][live]
    for E, col in zip(EPOCHS, BLUES):
        per = np.array([binned(deg, r * opt)[1] for r in S[f"defaults_E{E}"][:, live].astype(float)])
        x, _, n = binned(deg, opt)
        series(a, x, per.mean(0), n, col, "o", err=per.std(0, ddof=1) / np.sqrt(len(per)), label=f"{E} epochs")
    xo, yo, no = binned(deg, opt)
    a.plot(xo, yo, color=OPTIMUM, lw=1.8, zorder=5, label="exact optimum")
    a.set_xscale("log")
    a.set_xlabel("node degree")
    a.set_ylabel("balanced norm")
    a.legend(loc="upper right", handlelength=1.6)
    panel(a, "b", "BlogCatalog, window 5")

    report = {}
    for (name, folder), col, mk in zip(NETWORKS.items(), NETWORK_COLORS, NETWORK_MARKERS):
        x, r, n, gap, seeds = network(name, folder)
        bad = gap > ACCEPT
        label = name + (f" (starts differ {100 * gap:.2f}%)" if bad else "")
        series(b, x, r, n, col, mk, ls="--" if bad else "-", label=label)  # dashes alone mark an unaccepted optimum (#52)
        report[name] = dict(degree=x.tolist(), ratio=r.tolist(), nodes=n.tolist(), start_gap=gap, seeds=seeds)
    b.axhline(1, color=OPTIMUM, lw=1.0, zorder=1)
    b.set_xscale("log")
    b.set_xlabel("node degree")
    b.set_ylabel("trained / optimal norm")
    b.legend(loc="lower right", handlelength=1.6, fontsize=5.6, borderaxespad=0.2)
    panel(b, "c", "Six networks, 5 epochs")

    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    out = ROOT / "results/paper_figs/fig2_ratios.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    for k_, v in report.items():
        print(f"{k_:12s} gap {100 * v['start_gap']:.2f}%  ratio lowest bin {v['ratio'][0]:.2f}  "
              f"min {min(v['ratio']):.2f} max {max(v['ratio']):.2f}")


if __name__ == "__main__":
    main()
