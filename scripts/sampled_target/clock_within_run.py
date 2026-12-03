"""Clock check inside one run: at equal clock t_i(tau), do nodes of different degree reach the same
fraction of their optimal vector, whether they got that clock early (hubs) or late (rare nodes)?

This covers the low-clock range that clock_check.py could not (Schakel & Wilson has no node below
t = 33). Fraction reached = par (component along the node's own optimal vector / optimal norm) from
trajectory.npz; clock t_i(tau) = updates per epoch x step sizes summed up to snapshot tau.

Pass rule (written 2026-12-02, before running): pool (node, snapshot) points with t >= 1 in log-t
bins (4 per decade); within each bin split the points into degree groups 1-2, 3-9, 10-49, >= 50; in
every bin where at least two groups have >= 30 points, the spread of group medians is <= 0.05.
Reported alongside: the same for the perpendicular part, and par against degree at the last snapshot.
Input:  results/sampled_target/blog/trajectory.npz
Output: results/sampled_target/blog/clock_within_run.json
Run: .venv/bin/python -I scripts/sampled_target/clock_within_run.py
"""

import json
from pathlib import Path

import numpy as np

BLOG = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
GROUPS = [(1, 3), (3, 10), (10, 50), (50, 10**6)]


def main() -> None:
    z = np.load(BLOG / "trajectory.npz")
    deg, per_epoch = z["degree"], z["updates_per_epoch"]
    t = z["sum_alpha"][:, None] * per_epoch[None, :]
    D = np.broadcast_to(deg, t.shape)
    keep = t >= 1
    tt, dd, par, perp = t[keep], D[keep], z["par"][keep], z["perp"][keep]
    edges = 10 ** np.arange(0, np.log10(tt.max()) + 0.25, 0.25)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        inb = (tt >= a) & (tt < b)
        grp = {f"{lo}-{hi - 1 if hi < 10**6 else 'up'}": inb & (dd >= lo) & (dd < hi) for lo, hi in GROUPS}
        grp = {k: m for k, m in grp.items() if m.sum() >= 30}
        if len(grp) >= 2:
            med = {k: round(float(np.median(par[m])), 3) for k, m in grp.items()}
            pmed = {k: round(float(np.median(perp[m])), 3) for k, m in grp.items()}
            rows.append(dict(t=[round(float(a), 2), round(float(b), 2)], par=med, perp=pmed,
                             n={k: int(m.sum()) for k, m in grp.items()},
                             spread=round(max(med.values()) - min(med.values()), 3)))
    res = dict(bins=rows, max_spread=max(r["spread"] for r in rows),
               passed=bool(all(r["spread"] <= 0.05 for r in rows)))
    (BLOG / "clock_within_run.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        print(r["t"], "par", r["par"], "| perp", r["perp"], "| spread", r["spread"])
    print("max spread", res["max_spread"], "passed", res["passed"])


if __name__ == "__main__":
    main()
