"""Exploratory: is the low-degree lag 'weak modes of the optimum are learned last'?

The optimal score matrix X* = P diag(s) Q^T (opt_s0). For a trained run (U, V), the fraction of optimal
mode k it has learned is r_k = P_k^T (U V^T) Q_k / s_k. If rare nodes lagged because their optima sit in
weak (late) modes, each node's fraction reached would be predicted by sum_k r_k w_ik, w_ik = the share of
node i's optimal norm^2 in mode k.
Rule (written 2026-12-02, before running): predicted and observed bin medians of the part along the
optimal vector agree within 0.05 in every degree bin of fresh_s0 (defaults).
Result recorded in analysis/training_part_findings.md (it fails: rare nodes do not sit in weak modes).
Inputs: results/sampled_target/blog/defaults/{setup,opt_s0,fresh_s0,normal_s0}.npz
Run: .venv/bin/python -I scripts/sampled_target/mode_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory import balanced_factors  # noqa: E402

O = Path(__file__).resolve().parents[2] / "results/sampled_target/blog/defaults"
d = np.load(O / "setup.npz")["degree"]
opt = np.load(O / "opt_s0.npz", allow_pickle=True)
qu, ru = np.linalg.qr(opt["U"])
qv, rv = np.linalg.qr(opt["V"])
a, s, bt = np.linalg.svd(ru @ rv.T)
P, Q = qu @ a, qv @ bt.T
Ustar = P * np.sqrt(s)
n0 = np.linalg.norm(Ustar, axis=1)
w = Ustar**2 / (Ustar**2).sum(1, keepdims=True)
for f in ("fresh_s0.npz", "normal_s0.npz"):
    z = np.load(O / f, allow_pickle=True)
    r = np.diag((P.T @ z["U"]) @ (z["V"].T @ Q)) / s
    pred = w @ r
    Ub = balanced_factors(z["U"], z["V"])
    p_, _, q_ = np.linalg.svd(Ub.T @ Ustar)
    par = ((Ub @ (p_ @ q_)) * Ustar).sum(1) / n0**2
    print(f, "fraction of mode k learned, k = 1, 2, 5, 10, 20, 50, 100:", np.round(r[[0, 1, 4, 9, 19, 49, 99]], 3))
    gaps = []
    for lo, hi in [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 100), (100, 5000)]:
        m = (d >= lo) & (d < hi)
        gaps.append(abs(np.median(pred[m]) - np.median(par[m])))
        print(f"  degree [{lo},{hi}) observed {np.median(par[m]):.3f} predicted {np.median(pred[m]):.3f} "
              f"share of optimal norm^2 in top-10 modes {np.median(w[m][:, :10].sum(1)):.2f}")
    print(f"  max bin gap {max(gaps):.3f} -> {'pass' if max(gaps) <= 0.05 else 'fail'}")
