"""Core-periphery: optimal norm against the two parts of specificity, KL_i = -H(p_i) + X_i.

H(p_i) = -sum_j p_i(j) log p_i(j)   positive contexts only (no q)
X_i    = -sum_j p_i(j) log q_j      cross-entropy with the negative distribution (where q enters)

Input:  results/core_periphery/target.npz, precheck.npz (q, KL), opt_d100_s{0,1,2}.npz (norm = mean of 3 starts).
Run:    .venv/bin/python scripts/core_periphery/context_parts.py
Out:    results/core_periphery/context_parts.png, context_parts.json (Spearman, all probes and within each m)
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parents[2] / "results/core_periphery" / os.environ.get("CP_VARIANT", "")

t, z = np.load(OUT / "target.npz"), np.load(OUT / "precheck.npz")
m_of, probes, q, kl = t["m"], t["probes"], z["q"], z["kl"]
p = t["J"][probes] / t["J"][probes].sum(1, keepdims=True)
H = -(p * np.log(np.where(p > 0, p, 1))).sum(1)  # p = 0 on the diagonal
X = -(p * np.log(q)[None, :]).sum(1)
assert np.allclose(X - H, kl)
norm = np.mean([np.linalg.norm(np.load(OUT / f"opt_d100_s{s}.npz")["U"], axis=1)[probes] for s in range(3)], axis=0)

M_LIST = sorted(set(m_of.tolist()))
res = {}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, (key, x, lab) in zip(ax, (("H", H, "entropy of contexts H(p_i)  [no q]"),
                                 ("X", X, "cross-entropy -sum p log q  [q part]"),
                                 ("KL", kl, "specificity KL = X - H"))):
    for c, mm in enumerate(M_LIST):
        s = m_of == mm
        a.scatter(x[s], norm[s], s=10, color=f"C{c}", label=f"m={mm}")
    res[key] = dict(all=float(spearmanr(x, norm)[0]),
                    within={str(mm): float(spearmanr(x[m_of == mm], norm[m_of == mm])[0]) for mm in M_LIST})
    a.set_xlabel(lab)
    a.set_title(f"Spearman all {res[key]['all']:.2f}", fontsize=9)
ax[0].set_ylabel("optimal norm (d=100, mean of 3 starts)")
ax[0].legend(fontsize=8)
fig.suptitle("160 probes of degree 6, 20 clique cores; colour = communities touched", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "context_parts.png", dpi=150)
(OUT / "context_parts.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
