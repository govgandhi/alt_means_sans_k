"""Does the specificity result depend on the balanced split? Repeat it with gauge-free quantities.

Any factorization of the optimal scores X* = U V^T gives the same X*, so row statistics of X* do not depend
on how scores are split between centre and context vectors. Per node i, from opt_s0 of SETTING:
  score_norm_i   = |X*_i|                      (all contexts equally weighted)
  score_dev_i    = |X*_i - mean_j X*_ij|        (row centred: removes a node's overall offset)
  balanced_i     = balanced-gauge row norm      (what the other analyses use), for comparison
For each: rank correlation with specificity KL_q and with degree, and the partial correlations
(norm, log degree | KL_q) and (norm, KL_q | log degree), as in spec_check.py.
Check (written 2026-12-03, before running): the conclusions of spec_check.py hold if, for score_dev,
partial(norm, KL_q | log degree) >= 0.5 at both exponents and partial(norm, log degree | KL_q) is smaller in
size at exponent 1 than at 0.75.
Inputs: results/sampled_target/blog/{SETTING}/{opt_s0.npz, spec.npz}
Output: results/sampled_target/blog/gauge_free_check.json
Run: .venv/bin/python -I scripts/sampled_target/gauge_free_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec_check import partial_spearman, spearman  # noqa: E402
from trajectory import balanced_factors  # noqa: E402

B = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
res = {}
for st in ("defaults", "d_exp1"):
    o = np.load(B / st / "opt_s0.npz", allow_pickle=True)
    U, V = o["U"].astype(np.float64), o["V"].astype(np.float64)
    s = np.load(B / st / "spec.npz")
    deg, kq = s["degree"], s["kl_q"]
    live = np.abs(U).sum(1) > 0
    n = len(U)
    sn, sd = np.zeros(n), np.zeros(n)
    for i in range(0, n, 1000):
        X = U[i:i + 1000] @ V[live].T
        sn[i:i + 1000] = np.linalg.norm(X, axis=1)
        sd[i:i + 1000] = np.linalg.norm(X - X.mean(1, keepdims=True), axis=1)
    bal = np.linalg.norm(balanced_factors(U, V), axis=1)
    ld = np.log(deg)
    res[st] = {name: dict(rho_kl=spearman(v, kq), rho_logdeg=spearman(v, ld),
                          partial_logdeg_given_kl=partial_spearman(v, ld, kq),
                          partial_kl_given_logdeg=partial_spearman(v, kq, ld))
               for name, v in (("score_norm", sn), ("score_dev", sd), ("balanced", bal))}
d75, d1 = res["defaults"]["score_dev"], res["d_exp1"]["score_dev"]
res["check_passed"] = bool(d75["partial_kl_given_logdeg"] >= 0.5 and d1["partial_kl_given_logdeg"] >= 0.5
                           and abs(d1["partial_logdeg_given_kl"]) < abs(d75["partial_logdeg_given_kl"]))
(B / "gauge_free_check.json").write_text(json.dumps(res, indent=1))
for st in ("defaults", "d_exp1"):
    for name, r in res[st].items():
        print(f"{st:9s} {name:11s} rho(KL) {r['rho_kl']:+.3f}  rho(logdeg) {r['rho_logdeg']:+.3f}  "
              f"partial(deg|KL) {r['partial_logdeg_given_kl']:+.3f}  partial(KL|deg) {r['partial_kl_given_logdeg']:+.3f}")
print("check passed:", res["check_passed"])
