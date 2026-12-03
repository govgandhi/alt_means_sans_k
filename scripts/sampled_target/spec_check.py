"""Does the objective read specificity rather than frequency? (BlogCatalog, Gensim defaults, at the optimum)

Specificity of node i, from the expected pair counts alone (no training):
  p_i(j) = J_ij / sum_j J_ij                      node i's context distribution
  KL_q(i) = sum_j p_i(j) log(p_i(j) / q_j)        against Gensim's negative distribution q (exponent 0.75),
                                                  the distribution the objective scores contexts against
  KL_m(i) = same against the walk's context marginal (check that the choice of background does not matter)
Optimal norm: balanced-gauge row norm of opt_s0. Frequency: degree (and the expected pair count sum_j J_ij).

Pass rule (written 2026-12-03, before running):
  P1  at fixed frequency the optimal norm follows specificity: Spearman(optimal norm, KL_q) >= 0.7 in every
      degree group with >= 30 nodes. Groups: exact degree where that group has >= 30 nodes, otherwise log bins
      (4 per decade) over the remaining degrees, so low degrees are not binned at all.
  P2  frequency adds nothing once specificity is known: partial Spearman(optimal norm, log degree | KL_q),
      computed on all nodes without binning, is at most 0.2 in size.
Reported, not tested: KL spread within each group; partial Spearman(norm, KL_q | log degree); the same with
KL_m; the relation of norm^2 to KL_q.
Stages:
  compute   GPU server   KL_q, KL_m, pair-count sums from target.npy        -> defaults/spec.npz
  analyze   local        rules, per-node figure, summary                   -> defaults/spec_check.{json,png}
Run: CUDA_VISIBLE_DEVICES=0 python -I scripts/sampled_target/spec_check.py compute [SETTING] ; .venv/bin/python -I ... analyze [SETTING]

Exponent test (written 2026-12-03, before computing the d_exp1 optimum): Gensim's negative exponent 0.75
adds a log-degree term to the target (alpha != 1; population theory). Prediction: with exponent 1 (setting
d_exp1, otherwise defaults), the extra effect of degree at fixed specificity shrinks:
  E1  partial Spearman(optimal norm, log degree | KL_q) at d_exp1 is at most 0.2 in size (P2 there passes);
  E2  and it is smaller in size than at defaults (0.412).
P1 is re-run at d_exp1 as well. The d_exp1 optimum is accepted only if two solver starts agree as for defaults
(bin-median spread <= 0.5%).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402

SETTING = sys.argv[2] if len(sys.argv) > 2 else "defaults"
O = blog.out(SETTING)


def stage_compute() -> None:
    import torch

    J, _ = blog.load_target(SETTING)
    z = np.load(O / "setup.npz")
    Jt = torch.tensor(J, device="cuda")
    m = Jt.sum(1)
    p = Jt / m[:, None]
    q = torch.tensor(z["q"] / z["q"].sum(), device="cuda")
    marg = m / m.sum()
    lp = torch.where(p > 0, torch.log(p), torch.zeros_like(p))
    kl_q = (p * (lp - torch.log(q)[None, :])).sum(1)
    kl_m = (p * (lp - torch.log(marg)[None, :])).sum(1)
    np.savez(O / "spec.npz", kl_q=kl_q.cpu().numpy(), kl_m=kl_m.cpu().numpy(), pairs=m.cpu().numpy(), degree=z["degree"])
    print(f"[spec] KL_q range {float(kl_q.min()):.3f}-{float(kl_q.max()):.3f}")


def rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def partial_spearman(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ra, rb, rc = rank(a), rank(b), rank(c)
    res = lambda y: y - np.polyval(np.polyfit(rc, y, 1), rc)  # noqa: E731
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def groups(deg: np.ndarray) -> list[tuple[str, np.ndarray]]:
    out, used = [], np.zeros(len(deg), bool)
    for k in np.unique(deg):
        m = deg == k
        if m.sum() >= 30:
            out.append((f"degree {int(k)}", m)), used.__ior__(m)
    rest = ~used
    e = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, e)
    for b in np.unique(idx[rest]):
        m = rest & (idx == b)
        if m.sum() >= 30:
            out.append((f"degree {int(deg[m].min())}-{int(deg[m].max())}", m))
    return sorted(out, key=lambda g: np.median(deg[g[1]]))


def stage_analyze() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from trajectory import balanced_factors

    s = np.load(O / "spec.npz")
    opt = np.load(O / "opt_s0.npz", allow_pickle=True)
    norm = np.linalg.norm(balanced_factors(opt["U"], opt["V"]), axis=1)
    deg, kq, km = s["degree"], s["kl_q"], s["kl_m"]
    G = groups(deg)
    rows = [dict(group=name, n=int(m.sum()), median_degree=float(np.median(deg[m])),
                 spearman_norm_klq=spearman(norm[m], kq[m]), spearman_norm_klm=spearman(norm[m], km[m]),
                 klq_iqr=[float(np.quantile(kq[m], 0.25)), float(np.quantile(kq[m], 0.75))],
                 norm_iqr=[float(np.quantile(norm[m], 0.25)), float(np.quantile(norm[m], 0.75))]) for name, m in G]
    ld = np.log(deg)
    res = dict(
        groups=rows,
        P1=dict(min_spearman=min(r["spearman_norm_klq"] for r in rows), passed=all(r["spearman_norm_klq"] >= 0.7 for r in rows)),
        P2=dict(partial_norm_logdeg_given_klq=partial_spearman(norm, ld, kq)),
        reported=dict(spearman_norm_klq_all=spearman(norm, kq), spearman_norm_logdeg_all=spearman(norm, ld),
                      spearman_klq_logdeg_all=spearman(kq, ld),
                      partial_norm_klq_given_logdeg=partial_spearman(norm, kq, ld),
                      partial_norm_logdeg_given_klm=partial_spearman(norm, ld, km),
                      partial_norm_klm_given_logdeg=partial_spearman(norm, km, ld),
                      norm2_vs_klq_fit=np.polyfit(kq, norm**2, 1).tolist(),
                      norm2_vs_klq_r2=float(np.corrcoef(kq, norm**2)[0, 1] ** 2)))
    res["P2"]["passed"] = abs(res["P2"]["partial_norm_logdeg_given_klq"]) <= 0.2
    (O / "spec_check.json").write_text(json.dumps(res, indent=1))
    np.savez(O / "spec_check.npz", norm=norm, degree=deg, kl_q=kq, kl_m=km, pairs=s["pairs"])
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, indent=1))
    for r in rows:
        print(f"  {r['group']:>16} n={r['n']:5d}  rho(norm,KLq)={r['spearman_norm_klq']:.3f}  KLq IQR {r['klq_iqr'][0]:.2f}-{r['klq_iqr'][1]:.2f}")


if __name__ == "__main__":
    {"compute": stage_compute, "analyze": stage_analyze}[sys.argv[1]]()
