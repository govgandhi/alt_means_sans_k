"""Score O1-O3 of analysis/evidence_design.md on the exact optima of F and C (no training).

O1  F: within each degree class, small-community nodes have longer optimal vectors than large-community
    nodes, and the order of the four cell medians of optimal length equals the frozen KL order
    (frozen_predictions.json); in the balanced split AND in centred score norms.
O2  F: within each community size, optimal length differs between degree classes by less than it differs
    between community sizes within a degree class.
O3  C: optimal length falls with degree (rank correlation <= -0.5).
Acceptance: solver starts agree (bin-median spread <= 0.5%), as for BlogCatalog.
Output: results/sampled_target/factorial/objective_scores.json
Run: .venv/bin/python -I scripts/factorial/score_objective.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampled_target"))
from spec_check import partial_spearman, spearman  # noqa: E402
from trajectory import balanced_factors  # noqa: E402

R = Path(__file__).resolve().parents[2] / "results/sampled_target/factorial"
CELLS = ("small_low", "small_high", "large_low", "large_high")


def lengths(f: Path) -> tuple[np.ndarray, np.ndarray]:
    o = np.load(f, allow_pickle=True)
    U, V = o["U"].astype(np.float64), o["V"].astype(np.float64)
    bal = np.linalg.norm(balanced_factors(U, V), axis=1)
    dev = np.zeros(len(U))
    for i in range(0, len(U), 1000):
        X = U[i:i + 1000] @ V.T
        dev[i:i + 1000] = np.linalg.norm(X - X.mean(1, keepdims=True), axis=1)
    return bal, dev


def spread(stack: np.ndarray, deg: np.ndarray) -> float:
    e = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, e)
    meds = np.array([[np.median(x[idx == b]) for b in np.unique(idx) if (idx == b).sum() >= 10] for x in stack])
    return float((meds.max(0) / meds.min(0) - 1).max())


frozen = json.loads((R / "F/frozen_predictions.json").read_text())
nodes = np.load(R / "F/nodes.npz")
cell = {c: (nodes["small"] == c.startswith("small")) & (nodes["high"] == c.endswith("high")) for c in CELLS}
res = {}
for st in ("defaults", "d_exp1"):
    for g in ("F", "C"):
        files = sorted((R / g / st).glob("opt_s*.npz"))
        L = [lengths(f) for f in files]
        deg = np.load(R / g / st / "setup.npz")["degree"]
        kq = np.load(R / g / st / "spec.npz")["kl_q"]
        bal, dev = L[0]
        r = dict(starts=len(files), start_spread=spread(np.array([x[0] for x in L]), deg),
                 rho_len_logdeg=spearman(bal, np.log(deg)), rho_len_kl=spearman(bal, kq),
                 partial_len_kl_given_logdeg=partial_spearman(bal, kq, np.log(deg)),
                 partial_len_logdeg_given_kl=partial_spearman(bal, np.log(deg), kq))
        if g == "F":
            for name, v in (("balanced", bal), ("centred_scores", dev)):
                med = {c: float(np.median(v[cell[c]])) for c in CELLS}
                order = sorted(med, key=med.get, reverse=True)
                r[name] = dict(cell_median=med, order=order,
                               O1_within_degree=bool(med["small_low"] > med["large_low"] and med["small_high"] > med["large_high"]),
                               O1_order_matches_kl=order == frozen[st]["predicted_optimal_length_order"],
                               O2=bool(max(abs(med["small_low"] - med["small_high"]), abs(med["large_low"] - med["large_high"]))
                                       < min(abs(med["small_low"] - med["large_low"]), abs(med["small_high"] - med["large_high"]))))
        else:
            r["O3"] = r["rho_len_logdeg"] <= -0.5
        res[f"{g}_{st}"] = r
(R / "objective_scores.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
