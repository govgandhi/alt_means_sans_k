"""Stage 1 Step 2 gate, second candidate (analysis/structure_noise_split.md): soft configuration model.

Expected graph p_ij = c th_i th_j / (1 + c th_i th_j) on the Pareto theta of scripts/split/dcsbm.py
(K = 1). Walks from stationary, L = 80, Gensim window weights. Exact optimum x*; gates: tail energy
at rank 20 and structural-norm spread across degree bins. Scale `mean_degree` in MEANS.
Output: results/split/soft_config_gate.json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcsbm import NEG, OUT, RHO, WIN, graph  # noqa: E402
from dcsbm_uniform import top_svd  # noqa: E402

L, MEANS = 80, (10, 50, 200)


def optimum(mean_degree):
    theta = graph()[0]
    lo, hi = 1e-8, 1.0
    for _ in range(60):
        c = np.sqrt(lo * hi)
        Wt = np.outer(theta, theta) * c
        if (Wt / (1 + Wt)).sum(1).mean() < mean_degree:
            lo = c
        else:
            hi = c
    Wt = np.outer(theta, theta) * c
    Wt /= 1 + Wt
    deg = Wt.sum(1)
    P = Wt / deg[:, None]
    pi = deg / deg.sum()
    J, Pr = np.zeros_like(P), np.eye(len(P))
    for r in range(1, WIN + 1):
        Pr = Pr @ P
        J += RHO[r - 1] * (L - r) * pi[:, None] * Pr
    J = J + J.T
    q = pi**0.75
    q /= q.sum()
    M = J.sum(1, keepdims=True)
    return np.log(J) - np.log(NEG) - np.log(q)[None, :] - np.log(M - J), deg


def main() -> None:
    res = {}
    for md in MEANS:
        X, deg = optimum(md)
        U, s, _ = top_svd(X, 60)
        tot = float((X**2).sum())
        nrm = np.sqrt((U[:, :50] ** 2) @ s[:50])
        n20 = np.sqrt((U[:, :20] ** 2) @ s[:20])
        e = np.logspace(np.log10(deg.min()), np.log10(deg.max()) + 1e-9, 16)
        med = [(float(np.exp(np.log(deg[b]).mean())), float(np.median(nrm[b]))) for lo, hi in zip(e[:-1], e[1:])
               if (b := (deg >= lo) & (deg < hi)).sum() >= 50]
        m = [x[1] for x in med]
        res[md] = {"tail_r5": float(1 - (s[:5] ** 2).sum() / tot), "tail_r20": float(1 - (s[:20] ** 2).sum() / tot),
                   "norm_change_r20_vs_r50": float(np.max(np.abs(n20 / nrm - 1))), "max_degree": float(deg.max()),
                   "bins_k_norm": med, "spread": float(max(m) / min(m) - 1)}
        print(md, json.dumps(res[md]), flush=True)
    (OUT / "soft_config_gate.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
