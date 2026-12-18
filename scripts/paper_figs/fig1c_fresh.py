"""Fig. 1(c) with and without corpus reuse: expected BA graph, the three settings, balanced norm against degree.

(a) The existing Fig. 1(c) runs: one corpus (10 x N walks of 80 tokens) reused every epoch (results/step0/runs).
(b) The same runs with a fresh corpus every epoch, nothing else changed (results/step0/runs_fresh, train_fresh.py).
Dotted: exact optimum of Gensim's expected loss per setting, uniform walk starts (results/step0/optimum_ba_uniform.json); dashed: Qiu et al.
Points: per-seed bin means (4 log bins per decade, >= 10 nodes in every seed), mean +/- s.e. over 5 seeds;
hollow = fewer than 30 nodes in some seed. Same binning and style as Fig. 1.
Output: results/paper_figs/fig1c_fresh.{pdf,png,json}
Run: .venv/bin/python scripts/paper_figs/fig1c_fresh.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper_figs"))
import matplotlib.pyplot as plt  # noqa: E402
from style import MS, SETTING_LS, INK, MUTED, PAGE, SETTING_LABELS, SETTING_MARKERS, SETTINGS, panel, series, setup  # noqa: E402
from fig1 import seed_bins  # noqa: E402

OUT = ROOT / "results/paper_figs/fig1c_fresh.pdf"


def curve(folder: str, col: str):
    runs = [np.load(p) for p in sorted((ROOT / folder).glob(f"ba_{col}_s*.npz"))]
    assert len(runs) == 5, (folder, col, len(runs))
    return seed_bins([(r["x"].astype(float), r["balanced_norm"]) for r in runs])


def main() -> None:
    setup()
    opt = json.loads((ROOT / "results/step0/optimum_ba_uniform.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 2.6), constrained_layout=True, sharey=True)
    report = {}
    for ax, folder, title, letter in ((a, "results/step0/runs", "One corpus reused every epoch (Fig. 1c)", "a"),
                                      (b, "results/step0/runs_fresh", "Fresh walks every epoch", "b")):
        for col in SETTINGS:
            x, m, se, n = curve(folder, col)
            series(ax, x, m, n, SETTINGS[col], SETTING_MARKERS[col], err=se, ls=SETTING_LS[col])
            ox, om, _, _ = seed_bins([(np.array(r["degree"], float), np.array(r["norm"]["gensim"]))
                                      for r in opt["settings"][col]["runs"]])
            ax.plot(ox, om, color=SETTINGS[col], ls=":", lw=1.3)
            level = opt["settings"][col]["level_mean"]["gensim"]
            report[f"{letter} {col}"] = dict(degree=x.tolist(), norm=m.tolist(), excess=(m / level - 1).tolist())
        ax.axhline(opt["qiu_level"], color=INK, ls="--", lw=0.8, dashes=(4, 2))
        ax.set_xscale("log")
        ax.set_xlabel("node degree")
        panel(ax, letter, title)
    a.set_ylabel("balanced norm")
    handles = [plt.Line2D([], [], color=SETTINGS[k], lw=1.1, ls=SETTING_LS[k], marker=SETTING_MARKERS[k], ms=MS,
                          label=SETTING_LABELS[k].replace(" settings", "")) for k in SETTINGS]
    handles += [plt.Line2D([], [], color=MUTED, lw=1.3, ls=":", label="exact optimum"),
                plt.Line2D([], [], color=INK, lw=0.8, ls="--", dashes=(4, 2), label="Qiu et al. optimum")]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, handlelength=1.6, columnspacing=0.9)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        e = 100 * np.array(v["excess"])
        print(f"{k:5s} excess over optimum: lowest bin {e[0]:+.0f}%, min {e.min():+.0f}%, max {e.max():+.0f}%")


if __name__ == "__main__":
    main()
