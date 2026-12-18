"""Core-periphery step 1: minimum of the exact expected loss on the precheck graph (no training).

Input:  results/core_periphery/target.npz (J, N from precheck.py, Gensim defaults, W = 5).
Loss:   -sum_ij [J_ij log s(x_ij) + N_ij log s(-x_ij)], x = A_EFF U V^T + B_EFF (Gensim's effective
        sigmoid, as in scripts/sampled_target/blog.py). Same solver as blog.stage_optimum: Adam
        (1500 steps), then L-BFGS rounds in float64 with rebalancing, stopping when no group median
        norm (probes by m, plus cores) moves by > 1e-6 for 3 consecutive rounds.
Runs:   d = 100 (Gensim default) from starts 0, 1, 2; full rank d = n from start 0 (rank check).
Norm:   ||u_i|| in the balanced gauge.
Rule P2 (written before running): the median optimal norm (d = 100, start 0) falls strictly with m,
and the m = 1 vs m = 6 gap exceeds the larger of those two groups' interquartile ranges.

Run:  .venv-toy/bin/python scripts/core_periphery/optimum.py
Out:  results/core_periphery/opt_d{d}_s{s}.npz, optimum.json
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/core_periphery" / os.environ.get("CP_VARIANT", "")
A_EFF, B_EFF = 83 * 0.012, 83 * 0.012 * 6 - 6 - 0.006  # blog.py
# full rank (None) failed numerically on the first graph (NaN, then SVD error; cause not found); set CP_FULLRANK=1 to try it
RUNS = [(100, s) for s in map(int, os.environ.get("CP_STARTS", "0,1,2").split(","))] + ([(None, 0)] if os.environ.get("CP_FULLRANK") else [])
lsig = torch.nn.functional.logsigmoid


def solve(J: np.ndarray, N: np.ndarray, groups: list[np.ndarray], d: int, start: int) -> tuple[np.ndarray, np.ndarray, float]:
    n = J.shape[0]
    scale = J.sum() + N.sum()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Jt, Nt = torch.tensor(J / scale, device=dev), torch.tensor(N / scale, device=dev)
    g = torch.Generator().manual_seed(start)
    U = (0.1 * torch.randn(n, d, generator=g, dtype=torch.float64)).to(dev).requires_grad_()
    V = (0.1 * torch.randn(n, d, generator=g, dtype=torch.float64)).to(dev).requires_grad_()

    def lossf():
        x = A_EFF * (U @ V.T) + B_EFF
        return -(Jt * lsig(x) + Nt * lsig(-x)).sum()

    def rebalance():
        qu, ru = torch.linalg.qr(U.detach())
        qv, rv = torch.linalg.qr(V.detach())
        a, s, bt = torch.linalg.svd(ru @ rv.T)
        U.data, V.data = qu @ a * s.sqrt(), qv @ bt.T * s.sqrt()
        nrm = U.data.norm(dim=1).cpu().numpy()
        return np.array([np.median(nrm[gi]) for gi in groups])

    adam = torch.optim.Adam([U, V], lr=0.02)
    for _ in range(1500):
        adam.zero_grad()
        lossf().backward()
        adam.step()
    prev, calm = None, 0
    for r in range(500):
        rebalance()
        opt = torch.optim.LBFGS([U, V], lr=1, max_iter=100, history_size=50, tolerance_grad=0,
                                tolerance_change=0, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            ls = lossf()
            ls.backward()
            return ls

        opt.step(closure)
        med = rebalance()
        dmed = float(np.abs(med / prev - 1).max()) if prev is not None else np.inf
        calm = calm + 1 if dmed < 1e-6 else 0
        if calm >= 3:
            break
        prev = med
    print(f"  d={d} s={start}: {r + 1} L-BFGS rounds, last median move {dmed:.1e}, loss {float(lossf().detach()):.12f}", flush=True)
    return U.detach().cpu().numpy(), V.detach().cpu().numpy(), float(lossf().detach())


def main() -> None:
    torch.set_num_threads(8)
    z = np.load(OUT / "target.npz")
    J, N, m_of, probes = z["J"], z["N"], z["m"], z["probes"]
    M_LIST = sorted(set(m_of.tolist()))
    groups = [probes[m_of == m] for m in M_LIST] + [np.arange(probes.min())]
    norms, res = {}, {}
    for d, s in RUNS:
        d_ = d or J.shape[0]
        f = OUT / f"opt_d{d_}_s{s}.npz"
        if f.exists():  # reuse a finished solve
            U, loss = np.load(f)["U"], float(np.load(f)["loss"])
        else:
            U, V, loss = solve(J, N, groups, d_, s)
            np.savez(f, U=U, V=V, loss=loss)
        norms[(d_, s)] = np.linalg.norm(U, axis=1)
        res[f"d{d_}_s{s}"] = dict(loss=loss, group_median={str(m): float(np.median(norms[(d_, s)][gi]))
                                                           for m, gi in zip(M_LIST + ["core"], groups)})
    if not all((100, s) in norms for s in range(3)):  # CP_STARTS subset: solve only, summarize later
        return
    ref = norms[(100, 0)]
    res["start_agreement_max_rel"] = float(max(np.abs(norms[(100, s)] / ref - 1).max() for s in (1, 2)))
    if (J.shape[0], 0) in norms:
        res["full_rank_vs_d100_probe_max_rel"] = float(np.abs(norms[(J.shape[0], 0)][probes] / ref[probes] - 1).max())
    stats = []
    for m, gi in zip(M_LIST, groups):
        q1, med, q3 = np.percentile(ref[gi], [25, 50, 75])
        stats.append(dict(m=m, median=med, iqr=q3 - q1, min=ref[gi].min(), max=ref[gi].max()))
    meds = [t["median"] for t in stats]
    gap, iqr = meds[0] - meds[-1], max(stats[0]["iqr"], stats[-1]["iqr"])
    kl = np.load(OUT / "precheck.npz")["kl"]
    from scipy.stats import spearmanr
    res.update(stats=stats, gap=gap, iqr=iqr, monotone=bool(np.all(np.diff(meds) < 0)),
               P2_passed=bool(np.all(np.diff(meds) < 0) and gap > iqr),
               spearman_norm_kl=float(spearmanr(ref[probes], kl).statistic))
    (OUT / "optimum.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("d")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
