"""Build the slider page for the BlogCatalog training snapshots (trajectory.py).

Input:  results/sampled_target/blog/trajectory.npz
Output: results/sampled_target/blog/trajectory.html (self-contained; data embedded as JSON)
Run: .venv/bin/python -I scripts/sampled_target/trajectory_page.py
"""

import json
from pathlib import Path

import numpy as np

BLOG = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
TEMPLATE = Path(__file__).resolve().parent / "trajectory_page.html"


def main() -> None:
    z = np.load(BLOG / "trajectory.npz")
    deg, sub, nstar = z["degree"], z["subset"], z["opt_norm"]
    edges = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, edges)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
    bdeg = [float(np.exp(np.log(deg[idx == b]).mean())) for b in bins]
    med = lambda a: [[round(float(np.median(s[idx == b])), 4) for b in bins] for s in a]  # noqa: E731
    per_epoch = z["updates_per_epoch"]
    data = dict(
        progress=z["progress"].round(4).tolist(),
        sum_alpha=z["sum_alpha"].round(6).tolist(),
        node=dict(deg=deg[sub].astype(int).tolist(), par=z["par"][:, sub].round(4).tolist(),
                  perp=z["perp"][:, sub].round(4).tolist(), xy=z["xy"].round(4).tolist(),
                  opt_xy=z["opt_xy"].round(4).tolist(), opt_norm=nstar[sub].round(4).tolist(),
                  per_epoch=per_epoch[sub].round(1).tolist()),
        bins=dict(deg=[round(d, 2) for d in bdeg], n=[int((idx == b).sum()) for b in bins],
                  opt=[round(float(np.median(nstar[idx == b])), 4) for b in bins],
                  norm=med(z["norm"]), frac=med(z["norm"] / nstar)),
    )
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    (BLOG / "trajectory.html").write_text(html)
    print(f"[page] {len(html) / 1e6:.2f} MB, {len(sub)} nodes shown, {len(data['progress'])} snapshots")


if __name__ == "__main__":
    main()
