"""Fig. 2 (3 panels, page width): the two parts of the remainder.

(a) Expected BA graph of Fig. 1(c), the three settings, with a fresh corpus every epoch (results/step0/runs_fresh,
    scripts/step0/train_fresh.py); dotted = exact optimum per setting, dashed = Qiu et al.; y-range as the reused-corpus
    runs of Fig. 1(c). Per-seed bin means, mean +/- s.e. over 5 seeds.

(b) BlogCatalog, window 5 (Gensim defaults, fresh walks every epoch, overnight/train_run.py, 5 seeds): balanced norm
    against degree after 5, 10, 15, 20 epochs (light to dark blue) and the exact optimum (black). Each seed has its own
    optimum (Gensim's tables from its own corpus); black = mean over seeds of per-seed bin medians. Points = mean over
    seeds of per-seed bin medians, error bars = s.e. over seeds.
(c) Trained / optimal balanced norm (ratio of bin medians, per seed, then mean over seeds; error bars s.e. over seeds)
    against degree, Gensim defaults, fresh walks, 5 epochs; BlogCatalog 5 seeds, the other networks 3. Each seed is
    compared with its own optimum. A network with a rejected optimum (starts disagree by more than 0.5% in some
    degree-bin median) is drawn dashed; a seed whose optimum was rejected has no trained run (train_run.py skips it),
    so a network with no trained seed is not drawn and is listed in fig2_ratios.json.
Optimum: the solver start with the lowest final loss.
Inputs: results/step0/runs_fresh, results/step0/runs, results/step0/optimum_ba_uniform.json (a);
        results/paper_figs/fig2_inputs.npz (b, c; extracted on the cluster by scripts/paper_figs/fig2_inputs.py).
--sbm: (a) from the expected block model instead (results/illustration/sbm/summary_{defaults,d3}_{normal,fresh}.npz,
    scripts/paper_figs/fig1c_sbm.py, run_sbm_dims.sh, run_sbm_d3_reused.sh): trained / optimal balanced norm per node
    (same seed, optimum at the run's own d), communities pooled, against expected degree, Gensim defaults, 5 epochs:
    reused corpus at d = 100, fresh walks at d = 100, fresh walks at d = 3 (the d = 3 reused corpus overlaps the d = 3
    fresh curve within 0.003 and is not drawn); per-seed bin means, mean +/- s.e. over 5 seeds. Written to
    fig2_sbm.{pdf,png}, the paper's Fig. 2 since 2026-12-23 (fig2_real_networks, expected BA as (a), is archived in
    archive/figures_superseded/); (c) and fig2_ratios.json are the same in both modes.
Output: paper/current/figures/fig2_real_networks.{pdf,png}; results/paper_figs/fig2_ratios.json
--sbm --ratio: (a) as trained / optimal balanced norm per node (same seed), per community, Gensim defaults with the
    reused corpus of Fig. 1(c) and with fresh walks; written to fig2_sbm_ratio_preview.{pdf,png}.
--sbm --epochs: (a) as the block-model epoch series (results/illustration/sbm/summary_defaults_{normal,fresh}_e{5,10,15,20}.npz):
    community mean of the trained balanced norm against epochs 5-20, reused corpus and fresh walks, dotted = community
    mean of the exact optimum; fig2_sbm_epochs_preview.{pdf,png}.
Run: .venv/bin/python scripts/paper_figs/fig2.py [--sbm [--ratio | --epochs]]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper_figs"))
import matplotlib.pyplot as plt  # noqa: E402
from style import (MS, SETTING_LS, INK, MUTED, NETWORK_COLORS, NETWORK_MARKERS, OPTIMUM, PAGE, SETTING_LABELS, SETTING_MARKERS,
                   SETTINGS, binned,  # noqa: E402
                   log_bins, panel, plain_log_ticks, series, setup)

SBM = "--sbm" in sys.argv
RATIO = "--ratio" in sys.argv  # with --sbm: (a) as trained / optimal per community, reused and fresh corpus
EPOCHS_SBM = "--epochs" in sys.argv  # with --sbm: (a) as the epoch series (summary_defaults_*_e*.npz)
OUT = ROOT / ("paper/current/figures/" + ("fig2_sbm_epochs_preview.pdf" if EPOCHS_SBM else "fig2_sbm_ratio_preview.pdf"
                                          if RATIO else "fig2_sbm.pdf") if SBM
              else "paper/current/figures/fig2_real_networks.pdf")
EPOCHS = (5, 10, 15, 20)
BLUES = plt.cm.Blues(np.linspace(0.4, 0.95, len(EPOCHS)))
INPUTS = ROOT / "results/paper_figs/fig2_inputs.npz"
NETWORKS = {"BlogCatalog": "blog/defaults", "wiki-Vote": "wiki-Vote", "ca-AstroPh": "ca-AstroPh", "Cora": "subelj-cora-cora",
            "AS Internet": "as-22july06", "Bitcoin OTC": "bitcoinotc"}


def seed_runs(F, group: str, E: int) -> list[tuple]:
    """(degree, trained norm, optimum norm, meta) for every seed of GROUP that has a trained run at E epochs."""
    seeds = sorted({k.split("/")[-2] for k in F if k.startswith(group + "/seed")})
    out = []
    for s in seeds:
        k = f"{group}/{s}"
        if f"{k}/E{E}" in F:
            out.append((F[f"{k}/degree"].astype(float), F[f"{k}/E{E}"], F[f"{k}/opt"], json.loads(str(F[f"{k}/meta"]))))
    return out


def network(F, group: str):
    runs = seed_runs(F, group, 5)
    if not runs:
        return None
    k = runs[0][0]
    edges = log_bins(k)
    x, _, n = binned(k, runs[0][2], edges=edges)
    ratios = np.array([binned(d, t, edges=edges)[1] / binned(d, o, edges=edges)[1] for d, t, o, _ in runs])
    se = ratios.std(0, ddof=1) / np.sqrt(len(ratios)) if len(ratios) > 1 else None
    rejected = [m["optimum_start"] for *_, m in runs if not m["accepted"]]
    return x, ratios.mean(0), se, n, len(runs), max(m["spread"] for *_, m in runs), bool(rejected)


def main() -> None:
    setup()
    fig, (e, a, b) = plt.subplots(1, 3, figsize=(PAGE, 2.6), constrained_layout=True)

    from fig1 import seed_bins
    if SBM and EPOCHS_SBM:
        # (a) expected block model, Gensim defaults: community mean of the trained balanced norm (per seed; mean +/- s.e.
        # over seeds) against epochs, each run from the initial step size; reused corpus dashed squares, fresh walks solid
        # circles; dotted = community mean of the exact optimum (the same optima at every E)
        from fig1 import SBM_SHADES
        S, EP = ROOT / "results/illustration/sbm", (5, 10, 15, 20)
        z0 = np.load(S / "summary_defaults_normal_e5.npz")
        g, sizes = z0["community"], z0["sizes"]
        seeds = sorted({k.split("_")[0] for k in z0.files if k.endswith("_trained")})
        for mode, ls, mk, lab in (("normal", (0, (4, 1.6)), "s", "reused corpus"), ("fresh", "-", "o", "fresh walks")):
            z = {E: np.load(S / f"summary_defaults_{mode}_e{E}.npz") for E in EP}
            for k, shade in enumerate(SBM_SHADES):
                per = np.array([[z[E][f"{s}_trained"][g == k].mean() for E in EP] for s in seeds])
                series(e, np.array(EP, float), per.mean(0), np.full(len(EP), 10**9), shade, mk,
                       err=per.std(0, ddof=1) / np.sqrt(len(seeds)), ls=ls)
            e.plot([], [], color=MUTED, ls=ls, marker=mk, ms=MS, lw=1.1, label=f"Gensim defaults, {lab}")
        for k, shade in enumerate(SBM_SHADES):
            opt = np.mean([z0[f"{s}_optimum"][g == k].mean() for s in seeds])
            e.axhline(opt, color=shade, ls=":", lw=1.3, zorder=1)
            e.annotate(f"{sizes[k]:,} nodes", (21, opt), xytext=(0, 5), textcoords="offset points", va="center",
                       color=shade, fontsize=6.5)
        e.plot([], [], color=MUTED, ls=":", lw=1.3, label="optimum")
        e.xaxis.set_major_locator(plt.FixedLocator([5, 10, 15, 20]))
        e.xaxis.set_major_formatter(plt.FormatStrFormatter("%d"))
        e.set_xlim(3.5, 25.5)
        e.set_ylim(top=e.get_ylim()[1] + 0.35)
        e.set_xlabel("epochs")
        e.set_ylabel("balanced norm (community mean)")
        e.legend(loc="upper left", handlelength=2.2)
        panel(e, "a", "Block model: longer training")
    elif SBM and RATIO:
        # (a) expected block model, Gensim defaults: trained / optimal per node (same seed), per community (shade);
        # reused corpus (Fig. 1(c)) dashed with squares, fresh walks solid with circles
        from fig1 import SBM_SHADES
        S = ROOT / "results/illustration/sbm"
        for name, ls, mk, lab in (("normal", (0, (4, 1.6)), "s", "reused corpus"), ("fresh", "-", "o", "fresh walks")):
            z = np.load(S / f"summary_defaults_{name}.npz")
            deg, g, sizes = z["degree"], z["community"], z["sizes"]
            seeds = sorted({k.split("_")[0] for k in z.files if k.endswith("_trained")})
            for k, shade in enumerate(SBM_SHADES):
                sel = g == k
                x, m, se, n = seed_bins([(deg[sel], z[f"{s}_trained"][sel] / z[f"{s}_optimum"][sel]) for s in seeds])
                series(e, x, m, n, shade, mk, err=se, ls=ls)
                if name == "normal":
                    e.annotate(f"{sizes[k]:,} nodes", (x[-1], m[-1]), xytext=(4, 0), textcoords="offset points",
                               va="center", color=shade, fontsize=6.5)
            e.plot([], [], color=MUTED, ls=ls, marker=mk, ms=MS, lw=1.1, label=f"Gensim defaults, {lab}")
        e.axhline(1, color=OPTIMUM, lw=1.1, zorder=1, label="optimum")
        e.set_xscale("log")
        plain_log_ticks(e)
        e.set_xlim(right=e.get_xlim()[1] * 2.5)
        e.set_ylim(top=e.get_ylim()[1] + 0.06)
        e.set_xlabel("expected degree")
        e.set_ylabel("trained / optimal norm")
        e.legend(loc="upper left", handlelength=2.2)
        panel(e, "a", "Block model: reused vs fresh corpus")
    elif SBM:
        # (a) expected block model, Gensim defaults, 5 epochs: trained / optimal balanced norm per node (same seed), the
        # three communities pooled, against expected degree; one change at a time: reused corpus at d = 100 (Fig. 1(a);
        # dashed squares), fresh walks at d = 100 (solid circles), fresh walks at d = 3 (dash-dot triangles). Each run is
        # compared with the optimum at its own d. Hollow = thin bin, as everywhere.
        from fig1 import SBM_SHADES
        S = ROOT / "results/illustration/sbm"
        for setting, name, ls, mk, lab in (("defaults", "normal", (0, (4, 1.6)), "s", "reused corpus, d = 100"),
                                           ("defaults", "fresh", "-", "o", "fresh walks, d = 100"),
                                           ("d3", "fresh", (0, (5, 1.5, 1, 1.5)), "^", "fresh walks, d = 3")):
            z = np.load(S / f"summary_{setting}_{name}.npz")
            seeds = sorted({k.split("_")[0] for k in z.files if k.endswith("_trained")})
            x, m, se, n = seed_bins([(z["degree"], z[f"{s}_trained"] / z[f"{s}_optimum"]) for s in seeds])
            series(e, x, m, n, SBM_SHADES[1], mk, err=se, ls=ls, label=lab)
        e.axhline(1, color=OPTIMUM, lw=1.0, zorder=1, label="optimum")
        e.set_xscale("log")
        plain_log_ticks(e)
        e.set_xlabel("expected degree")
        e.set_ylabel("trained / optimal norm")
        e.set_ylim(top=e.get_ylim()[1] + 0.07)
        e.legend(loc="upper left", handlelength=2.6)
        panel(e, "a", "Block model: fresh walks, then d = 3")
    else:
        draw_ba(e)

    rest(fig, e, a, b)


def draw_ba(e) -> None:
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


def rest(fig, e, a, b) -> None:

    F = np.load(INPUTS)
    for E, col in zip(EPOCHS, BLUES):
        runs = seed_runs(F, "blog/defaults", E)
        deg = runs[0][0]
        per = np.array([binned(d, t)[1] for d, t, _, _ in runs])
        x, _, n = binned(deg, runs[0][2])
        series(a, x, per.mean(0), n, col, "o", err=per.std(0, ddof=1) / np.sqrt(len(per)), label=f"{E} epochs")
    opt = np.array([binned(d, o)[1] for d, _, o, _ in seed_runs(F, "blog/defaults", 5)])
    xo, _, _ = binned(deg, runs[0][2])
    a.plot(xo, opt.mean(0), color=OPTIMUM, lw=1.8, zorder=5, label="exact optimum")
    opt_seed_range = float((opt.max(0) / opt.min(0) - 1).max())
    a.set_xscale("log")
    a.set_xlabel("node degree")
    a.set_ylabel("balanced norm")
    a.legend(loc="upper right", handlelength=1.6)
    panel(a, "b", "BlogCatalog, window 5")

    report = {"blog_defaults_optimum_max_seed_range": opt_seed_range}
    drawn = 0
    for (name, group), col, mk in zip(NETWORKS.items(), NETWORK_COLORS, NETWORK_MARKERS):
        r = network(F, group)
        if r is None:
            report[name] = dict(drawn=False, reason="no trained run: train_run.py skips seeds whose optimum is rejected")
            continue
        x, ratio, se, n, seeds, spread, bad = r
        drawn += 1
        label = f"{name} ({seeds} seed{'s' if seeds > 1 else ''})"
        series(b, x, ratio, n, col, mk, err=se, ls="--" if bad else "-", label=label)  # dashes alone mark an unaccepted optimum (#52)
        report[name] = dict(drawn=True, degree=x.tolist(), ratio=ratio.tolist(), nodes=n.tolist(), seeds=seeds,
                            max_start_spread=spread, rejected_optimum=bad)
    b.axhline(1, color=OPTIMUM, lw=1.0, zorder=1)
    b.set_xscale("log")
    b.set_xlabel("node degree")
    b.set_ylabel("trained / optimal norm")
    b.legend(loc="lower right", handlelength=1.6, fontsize=5.6, borderaxespad=0.2)
    panel(b, "c", f"{drawn} networks, 5 epochs")

    for ax in ((a, b) if SBM and EPOCHS_SBM else (e, a, b)):  # the epoch axis is linear
        plain_log_ticks(ax)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    if not (SBM and (RATIO or EPOCHS_SBM)):  # the exploratory variants leave the paper's ratio report alone
        out = ROOT / "results/paper_figs/fig2_ratios.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
    print(f"BlogCatalog optimum, max seed-to-seed range of bin medians {100 * opt_seed_range:.2f}%")
    for k_, v in report.items():
        if isinstance(v, dict) and v["drawn"]:
            print(f"{k_:12s} seeds {v['seeds']}  spread {100 * v['max_start_spread']:.2f}%  ratio lowest bin {v['ratio'][0]:.3f}  "
                  f"min {min(v['ratio']):.3f} max {max(v['ratio']):.3f}  nodes {v['nodes']}")
        elif isinstance(v, dict):
            print(f"{k_:12s} not drawn: {v['reason']}")


if __name__ == "__main__":
    main()
