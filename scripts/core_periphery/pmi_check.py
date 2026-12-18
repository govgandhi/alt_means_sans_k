"""Exploratory: what does the optimal probe norm match on the core-periphery graphs?

Target row (full-rank stationarity, J s(-x) = N s(x)):  x*_ij = log(J_ij / N_ij),  T_ij = (x*_ij - B_EFF) / A_EFF.
Predictors (written before computing), compared with the optimal norm ||u_i|| (d=100, balanced, start 0):
  a  KL(p_i || q)                                   baseline
  b  ||T_i V (V^T V)^-1|| over contexts with J>0    unweighted LS in span V (near-tautological: uses optimal V)
  c  weighted LS, weights s'(x_ij)(J_ij+N_ij)        loss curvature at the optimum (also uses optimal V)
  d  sqrt(sum_c n_c * Tbar_c^2) / const proxy:       V-free; Tbar_c = J-weighted mean target in community c,
     summed over communities with >1% of p_i      ("m roughly orthogonal directions, sum of squares")
  e  log M_i                                        null
Pass (per construction): Spearman(pred, norm) > 0.8 over probes AND group-median order in m matches.

Input:  results/core_periphery/{,balanced,disjoint,four}/target.npz, precheck.npz, opt_d100_s0.npz
Run:    .venv/bin/python scripts/core_periphery/pmi_check.py
Out:    results/core_periphery/pmi_check.png, pmi_check.json
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2] / "results/core_periphery"
A_EFF, B_EFF = 83 * 0.012, 83 * 0.012 * 6 - 6 - 0.006
VARIANTS = ("", "balanced", "disjoint", "four")
sig = lambda x: 1 / (1 + np.exp(-x))

res = {}
fig, ax = plt.subplots(len(VARIANTS), 5, figsize=(17, 13))
for row, v in zip(ax, VARIANTS):
    t, z, o = np.load(ROOT / v / "target.npz"), np.load(ROOT / v / "precheck.npz"), np.load(ROOT / v / "opt_d100_s0.npz")
    J, N, m_of, probes, comm = t["J"], t["N"], t["m"], t["probes"], t["comm"]
    U, V = o["U"], o["V"]
    norm = np.linalg.norm(U[probes], axis=1)
    M = sorted(set(m_of.tolist()))
    pb, pc, pd = [], [], []
    for i in probes:
        pos = J[i] > 0
        T = (np.log(J[i, pos] / N[i, pos]) - B_EFF) / A_EFF
        Vp = V[pos]
        pb.append(np.linalg.norm(np.linalg.lstsq(Vp, T, rcond=None)[0]))
        x = A_EFF * Vp @ U[i] + B_EFF
        w = np.sqrt(sig(x) * sig(-x) * (J[i, pos] + N[i, pos]))
        pc.append(np.linalg.norm(np.linalg.lstsq(Vp * w[:, None], T * w, rcond=None)[0]))
        p = J[i, pos] / J[i, pos].sum()
        cs = comm[np.flatnonzero(pos)]
        tot = 0.0
        for c in np.unique(cs):
            s = cs == c
            if p[s].sum() > 0.01:
                tot += (p[s] @ T[s] / p[s].sum()) ** 2
        pd.append(np.sqrt(tot))
    preds = dict(a_KL=z["kl"], b_LS=np.array(pb), c_WLS=np.array(pc), d_comm_sumsq=np.array(pd),
                 e_logM=np.log(J[probes].sum(1)))
    # Gram of community-mean context vectors (cores only), cosine
    n_core = probes.min()
    cm = np.array([V[:n_core][comm[:n_core] == c].mean(0) for c in np.unique(comm[:n_core])])
    cn = cm / np.linalg.norm(cm, axis=1, keepdims=True)
    G = cn @ cn.T
    off = G[~np.eye(len(G), dtype=bool)]
    r = dict(actual={str(mm): float(np.median(norm[m_of == mm])) for mm in M},
             community_cos=dict(mean=float(off.mean()), min=float(off.min()), max=float(off.max())), preds={})
    act_order = np.argsort([r["actual"][str(mm)] for mm in M]).tolist()
    for k, y in preds.items():
        med = {str(mm): float(np.median(y[m_of == mm])) for mm in M}
        rho = float(spearmanr(y, norm)[0])
        order_ok = np.argsort([med[str(mm)] for mm in M]).tolist() == act_order
        r["preds"][k] = dict(spearman=rho, medians=med, order_matches=bool(order_ok), passed=bool(rho > 0.8 and order_ok))
    res[v or "first"] = r
    for a, (k, y) in zip(row, preds.items()):
        for c, mm in enumerate(M):
            s = m_of == mm
            a.scatter(y[s], norm[s], s=6, color=f"C{c}", label=f"m={mm}")
        a.set_title(f"{v or 'first'}: {k}  rho={r['preds'][k]['spearman']:.2f}", fontsize=8)
    row[0].set_ylabel("optimal norm")
ax[0, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(ROOT / "pmi_check.png", dpi=120)
(ROOT / "pmi_check.json").write_text(json.dumps(res, indent=1))
for v, r in res.items():
    print(f"\n== {v}  community cos {r['community_cos']}")
    print("   actual  ", {k: round(x, 3) for k, x in r["actual"].items()})
    for k, p in r["preds"].items():
        print(f"   {k:14s} rho={p['spearman']:+.2f} order={'Y' if p['order_matches'] else 'n'}", {kk: round(x, 3) for kk, x in p["medians"].items()})
