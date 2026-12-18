"""Exploratory: on the expected BA graph of Fig. 1(c), which training knobs bring trained norms back to the optimum?

Gensim defaults only (the only setting with these runs), N = 10^4, balanced norm against degree.
(a) Corpus reuse: 10 walks per node reused for 5 epochs (as in Fig. 1(c)) vs 50 walks per node seen once (same tokens,
    same step-size schedule, no reuse) vs 250 walks per node seen once (5x the tokens, no reuse).
(b) Step size: 10 walks x 5 epochs, reused, at starting step 0.025 (Gensim default), 0.018, 0.0125.
Dotted: exact optimum of Gensim's expected loss at defaults (1.304, results/step0/optimum_ba.json).
Points: per-seed bin means (4 log bins per decade, >= 10 nodes), mean +/- s.e. over 5 seeds.
Inputs: results/ba_mechanism/vectors/ba_W{10,50,250}_E{5,1}_s*_alpha0.025.npz (full vectors; flat_repeat_test.py),
        results/ba_mechanism/runs/ba_W10_E5_s*_alpha{0.018,0.0125}.npz (train_cell.py).
Output: results/paper_figs/fig1c_knobs.{pdf,png}
Run: .venv/bin/python scripts/paper_figs/fig1c_knobs.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper_figs"))
import matplotlib.pyplot as plt  # noqa: E402
from style import MUTED, OPTIMUM, PAGE, balanced_center, log_bins, panel, series, setup  # noqa: E402,F401

VEC, RUNS = ROOT / "results/ba_mechanism/vectors", ROOT / "results/ba_mechanism/runs"
OUT = ROOT / "results/paper_figs/fig1c_knobs.pdf"
SEEDS = range(5)


def seed_bins(pairs):
    edges = log_bins(np.concatenate([k for k, _ in pairs]))
    per = []
    for k, y in pairs:
        idx = np.digitize(k, edges)
        per.append({b: (y[idx == b].mean(), (idx == b).sum(), np.log(k[idx == b]).mean()) for b in np.unique(idx)})
    keep = sorted(b for b in per[0] if all(b in s and s[b][1] >= 10 for s in per))
    st = np.array([[s[b] for b in keep] for s in per])
    m = st[..., 0]
    return np.exp(st[..., 2].mean(0)), m.mean(0), m.std(0, ddof=1) / np.sqrt(len(m)), st[..., 1].min(0)


def from_vectors(W: int, E: int):
    out = []
    for s in SEEDS:
        z = np.load(VEC / f"ba_W{W}_E{E}_s{s}_alpha0.025.npz")
        out.append((z["degree"].astype(float), np.linalg.norm(balanced_center(z["center"], z["context"]), axis=1)))
    return seed_bins(out)


def from_runs(alpha: str):
    return seed_bins([(np.load(RUNS / f"ba_W10_E5_s{s}_alpha{alpha}.npz")["degree"].astype(float),
                       np.load(RUNS / f"ba_W10_E5_s{s}_alpha{alpha}.npz")["balanced_norm"]) for s in SEEDS])


def main() -> None:
    setup()
    opt = json.loads((ROOT / "results/step0/optimum_ba.json").read_text())["settings"]["A"]["level_mean"]["gensim"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 2.5), constrained_layout=True, sharey=True)
    blues = plt.cm.Blues(np.linspace(0.45, 0.95, 3))
    report = {}
    for (lab, W, E), col, mk in zip((("10 walks, reused 5 epochs (Fig. 1c)", 10, 5),
                                     ("50 walks, seen once (same tokens)", 50, 1),
                                     ("250 walks, seen once (5x tokens)", 250, 1)), ("#0072B2", "#E69F00", "#CC79A7"),
                                    "os^"):
        x, m, se, n = from_vectors(W, E)
        series(a, x, m, n, col, mk, err=se, label=lab)
        report[lab] = dict(degree=x.tolist(), norm=m.tolist(), excess=(m / opt - 1).tolist())
    for (lab, al), col in zip((("step 0.025 (default)", None), ("step 0.018", "0.018"), ("step 0.0125", "0.0125")),
                              blues[::-1]):
        x, m, se, n = from_vectors(10, 5) if al is None else from_runs(al)
        series(b, x, m, n, col, "o", err=se, label=lab)
        report[lab] = dict(degree=x.tolist(), norm=m.tolist(), excess=(m / opt - 1).tolist())
    for ax, t, letter in ((a, "Corpus reuse (Gensim defaults)", "a"), (b, "Step size (reused corpus, 5 epochs)", "b")):
        ax.axhline(opt, color=OPTIMUM, ls=":", lw=1.3, label=f"exact optimum ({opt:.3f})")
        ax.set_xscale("log")
        ax.set_xlabel("node degree")
        ax.legend(loc="upper left", handlelength=1.6)
        panel(ax, letter, t)
    a.set_ylabel("balanced norm")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    (OUT.with_suffix(".json")).write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        print(f"{k:40s} excess over optimum: lowest bin {100 * v['excess'][0]:+.1f}%  max {100 * max(v['excess']):+.1f}%")


if __name__ == "__main__":
    main()
