"""Score the F specificity test (analysis/f_specificity_spec.md, frozen before the runs).

Per node: absolute shortfall a = optimal - trained balanced norm at the end of each run (summary.npz: length =
trained / optimal, opt_length = optimal), averaged over 5 seeds. Low-degree class, exact degrees with >= 10
nodes in each community size. Per degree: difference of means (small - large) and its standard error;
pooled: inverse-variance weighted mean with a 95% interval.
Inputs:  results/sampled_target/factorial/F/{nodes.npz, defaults/runs/E{E}_s{seed}/summary.npz}
Output:  results/sampled_target/factorial/F/specificity_test.json
Run:     python -I scripts/factorial/f_specificity.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "results/sampled_target/factorial/F"
EPOCHS, SEEDS, MIN_NODES, BAND = (5, 20), range(5), 10, 0.02


def estimate(a: np.ndarray, deg: np.ndarray, small: np.ndarray, low: np.ndarray) -> dict:
    per = []
    for d in np.unique(deg[low]).astype(int):
        s, l = low & small & (deg == d), low & ~small & (deg == d)
        if s.sum() < MIN_NODES or l.sum() < MIN_NODES:
            continue
        diff = a[s].mean() - a[l].mean()
        se = np.sqrt(a[s].var(ddof=1) / s.sum() + a[l].var(ddof=1) / l.sum())
        per.append(dict(degree=int(d), n_small=int(s.sum()), n_large=int(l.sum()), diff=float(diff), se=float(se)))
    w = np.array([1 / p["se"] ** 2 for p in per])
    est = float((w * [p["diff"] for p in per]).sum() / w.sum())
    se = float(1 / np.sqrt(w.sum()))
    lo, hi = est - 1.96 * se, est + 1.96 * se
    reading = ("specificity reduces the shortfall" if hi < 0 else "specificity increases the shortfall" if lo > 0
               else f"no effect larger than {BAND}" if -BAND < lo and hi < BAND else "interval too wide")
    return dict(pooled_diff=est, se=se, ci95=[lo, hi], reading=reading, per_degree=per)


def main() -> None:
    nodes = np.load(F / "nodes.npz")
    res = {}
    for E in EPOCHS:
        runs = [np.load(F / "defaults/runs" / f"E{E}_s{s}" / "summary.npz") for s in SEEDS]
        opt = runs[0]["opt_length"]
        a = np.mean([opt * (1 - z["length"][-1]) for z in runs], 0)
        deg = runs[0]["degree"]
        low = ~nodes["high"] & (opt > 0)
        res[f"E{E}"] = estimate(a, deg, nodes["small"], low)
    (F / "specificity_test.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {x: v[x] for x in ("pooled_diff", "ci95", "reading")} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
