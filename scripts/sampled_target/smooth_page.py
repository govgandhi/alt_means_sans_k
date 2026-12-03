"""Build the smooth-walk vs Gensim slider page.

Inputs:  results/sampled_target/blog/trajectory.npz (Gensim fresh-walk replay, seed 0)
         results/sampled_target/blog/defaults/smooth/{report.json,report_series.npz} (smooth_walk.py report)
         results/sampled_target/blog/defaults/eval.json (expected loss of the optimum and of the Gensim runs)
Output:  results/sampled_target/blog/defaults/smooth/smooth.html
Run: .venv/bin/python -I scripts/sampled_target/smooth_page.py
"""

import json
from pathlib import Path

import numpy as np

BLOG = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
SMOOTH = BLOG / "defaults/smooth"


def main() -> None:
    tr, rs = np.load(BLOG / "trajectory.npz"), np.load(SMOOTH / "report_series.npz")
    rep = json.loads((SMOOTH / "report.json").read_text())
    ev = json.loads((BLOG / "defaults/eval.json").read_text())["expected_loss"]
    K = rep["verdict"]["K"]
    deg, sub, nstar = tr["degree"], tr["subset"], tr["opt_norm"]
    assert np.allclose(rs["opt_norm"], nstar) and np.allclose(rs[f"K{K}_progress"], tr["progress"])
    edges = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, edges)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
    med = lambda a: [[round(float(np.median(s[idx == b])), 4) for b in bins] for s in a]  # noqa: E731
    fresh = rs["fresh_ratio"]
    v = rep["verdict"]
    closed = [c for c in v["fraction_of_gensim_shortfall_closed"] if c is not None]
    if v["A_too_little_optimization"]:
        head = "Without noise the shortfall stays: rare nodes are short because 5 epochs of optimization is not enough."
    elif v["B_noise"]:
        head = "Without noise every degree reaches its optimal norm: the low-degree shortfall in Gensim is caused by sampling noise."
    elif closed and max(closed) < 0:
        head = ("Without noise the low-degree shortfall is larger, not smaller: noise is not what holds rare nodes back. "
                "Neither pre-written outcome passed (the smooth walk is not within 0.05 of Gensim in every bin).")
    else:
        head = "Without noise the smooth walk closes part of the low-degree shortfall: both optimization time and noise contribute."
    detail = (f"Pass rule (written before running): within 0.05 of Gensim in every degree bin means too little optimization; "
              f"within 0.05 of the optimum means noise. Largest gap to Gensim {v['max_gap_to_gensim']:.3f}, to the optimum "
              f"{v['max_gap_to_optimum']:.3f}. Share of Gensim's shortfall closed, per bin with a shortfall: "
              f"{', '.join(f'{c:.0%}' for c in closed)}. Sub-steps per epoch: {K}; doubling them changed bin medians by at most "
              f"{rep['convergence']['max_bin_change_on_doubling'][-1]:.4f}.")
    gl = [ev[k] for k in ev if k.startswith("fresh")]
    data = dict(
        progress=tr["progress"].round(4).tolist(),
        node=dict(deg=deg[sub].astype(int).tolist(), gpar=tr["par"][:, sub].round(4).tolist(), gperp=tr["perp"][:, sub].round(4).tolist(),
                  spar=rs[f"K{K}_par"][:, sub].round(4).tolist(), sperp=rs[f"K{K}_perp"][:, sub].round(4).tolist()),
        bins=dict(deg=[round(float(np.exp(np.log(deg[idx == b]).mean())), 2) for b in bins], n=[int((idx == b).sum()) for b in bins],
                  gensim_ratio=med(tr["norm"] / nstar), smooth_ratio=med(rs[f"K{K}_ratio"]),
                  gensim_final=[round(float(np.median(fresh[idx == b])), 4) for b in bins]),
        loss=dict(smooth=rs[f"K{K}_loss"].tolist(), optimum=ev["opt_s0"], gensim_final=[min(gl), max(gl)]),
        verdict=dict(headline=head, detail=detail),
        notes=[f"Frames show {len(sub)} nodes (up to 40 per degree bin); curves and the table use all 10,312 nodes. Norms are in the balanced split of each score between centre and context vectors; trained vectors are rotated onto the optimum before splitting.",
               "Gensim panel: one fresh-walk run (seed 0) read at 27 points. Table's Gensim row: mean over the five fresh-walk runs at the end.",
               "Smooth walk: Gensim's average update over one corpus (its sigmoid table and ±6 skip), from Gensim's seed-0 start, with Gensim's step-size schedule. Computed on ash (A100).",
               "Sources: <code>scripts/sampled_target/smooth_walk.py</code>, <code>trajectory.py</code>, <code>smooth_page.py</code>; data in <code>results/sampled_target/blog/defaults/smooth/</code>."],
    )
    html = (Path(__file__).resolve().parent / "smooth_page.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    (SMOOTH / "smooth.html").write_text(html)
    print(f"[page] {len(html) / 1e6:.2f} MB; {head}")


if __name__ == "__main__":
    main()
