"""Build the norm-degree-curve-over-training slider page (BlogCatalog, Gensim defaults).

Curves per snapshot (27 points, epoch 0 to 5): balanced norm against degree, median and interquartile
range per degree bin (4 bins per decade, >= 10 nodes), for
  Gensim       one fresh-walk run, seed 0 (trajectory.npz)
  smooth walk  Gensim's average update, no sampling noise, finest sub-step count (smooth_walk.py report)
  optimum      opt_s0, fixed
Inputs:  results/sampled_target/blog/trajectory.npz, results/sampled_target/blog/defaults/smooth/{report.json,report_series.npz}
Output:  results/sampled_target/blog/defaults/smooth/curve.html
Run: .venv/bin/python -I scripts/sampled_target/curve_page.py
"""

import json
from pathlib import Path

import numpy as np

BLOG = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
SMOOTH = BLOG / "defaults/smooth"


def main() -> None:
    tr, rs = np.load(BLOG / "trajectory.npz"), np.load(SMOOTH / "report_series.npz")
    K = json.loads((SMOOTH / "report.json").read_text())["verdict"]["K"]
    deg, nstar = tr["degree"], tr["opt_norm"]
    assert np.allclose(rs["opt_norm"], nstar) and np.allclose(rs[f"K{K}_progress"], tr["progress"])
    edges = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, edges)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]

    def q(series: np.ndarray) -> list:
        return [[[round(float(np.quantile(s[idx == b], p)), 4) for b in bins] for p in (0.25, 0.5, 0.75)] for s in series]

    data = dict(progress=tr["progress"].round(4).tolist(),
                deg=[round(float(np.exp(np.log(deg[idx == b]).mean())), 2) for b in bins],
                n=[int((idx == b).sum()) for b in bins],
                opt=q(nstar[None])[0], gensim=q(tr["norm"]), smooth=q(rs[f"K{K}_ratio"] * nstar[None]))
    html = (Path(__file__).resolve().parent / "curve_page.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    (SMOOTH / "curve.html").write_text(html)
    print(f"[page] {len(html) / 1e6:.2f} MB, {len(bins)} bins, {len(data['progress'])} snapshots, K = {K}")


if __name__ == "__main__":
    main()
