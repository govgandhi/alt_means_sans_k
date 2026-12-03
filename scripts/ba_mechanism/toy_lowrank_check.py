"""Fresh test of the low-rank noise-fitting theory (analysis/ba_turnover_theory.md, F1-F2).

Plain full-batch GD on the toy of toy_ratio_check.py, trained to t = 100,000.
E(N, d) = sum over nodes of (squared balanced norm - same from the expected-loss run).
Predicted E ratios = ratios of S(N, d) = sum of the top d-1 singular values of
T = p_hat_ij / pi_j - 1 (unseen pairs at -1, the linearized value).
F1: E(N,16)/E(4N,16);  F2: E(N,32)/E(N,16).  Pass: 3-seed mean within x[0.8, 1.25].
Output: results/ba_mechanism/toy_lowrank_check.json. Run: python3 scripts/ba_mechanism/toy_lowrank_check.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

n, k, lr, N0, T_END = 300, 5, 0.02, 150_000, 100_000
SEEDS = [0, 1, 2]
JOBS = [(s, z, d) for s in SEEDS for z, d in [(N0, 16), (4 * N0, 16), (None, 16), (N0, 32), (None, 32)]]
OUT = Path(__file__).resolve().parents[2] / "results/ba_mechanism/toy_lowrank_check.json"


def corpus(seed, size):
    w = 2 * (1 - np.random.default_rng(seed).random(n)) ** (-1 / 1.5)
    pi = w / w.sum()
    if size is None:
        return pi, None
    pairs = np.random.default_rng(1000 + seed).choice(n * n, size=size, p=np.outer(pi, pi).ravel())
    return pi, np.bincount(pairs, minlength=n * n).reshape(n, n)


def run(job):
    seed, size, d = job
    pi, C = corpus(seed, size)
    if C is None:
        Wp = n * np.outer(pi, pi)
        Wm = k * Wp
    else:
        Wp, Wm = n * C / size, k * n * np.outer(C.sum(1) / size, pi)
    r = np.random.default_rng(seed + 100)
    U, V = r.normal(0, 0.1, (n, d)), r.normal(0, 0.1, (n, d))
    for _ in range(T_END):
        R = -Wp * expit(-(U @ V.T)) + Wm * expit(U @ V.T)
        U, V = U - lr * R @ V, V - lr * R.T @ U
    S = np.linalg.svd(U @ V.T, compute_uv=False)
    return job, float(S.sum())  # sum of squared balanced norms = nuclear norm


def theory(seed, size, d):
    pi, C = corpus(seed, size)
    T = (C / C.sum(1, keepdims=True)) / pi[None, :] - 1
    return float(np.linalg.svd(T, compute_uv=False)[: d - 1].sum())


def main() -> None:
    with ProcessPoolExecutor(12) as ex:
        tot = dict(ex.map(run, JOBS))
    rows = []
    for s in SEEDS:
        E = {(z, d): tot[(s, z, d)] - tot[(s, None, d)] for z, d in [(N0, 16), (4 * N0, 16), (N0, 32)]}
        rows.append({"seed": s,
                     "F1_obs": E[(N0, 16)] / E[(4 * N0, 16)], "F1_pred": theory(s, N0, 16) / theory(s, 4 * N0, 16),
                     "F2_obs": E[(N0, 32)] / E[(N0, 16)], "F2_pred": theory(s, N0, 32) / theory(s, N0, 16)})
    summary = {f: {"obs": np.mean([r[f"{f}_obs"] for r in rows]), "pred": np.mean([r[f"{f}_pred"] for r in rows])}
               for f in ("F1", "F2")}
    for v in summary.values():
        v["pass"] = bool(0.8 <= v["obs"] / v["pred"] <= 1.25)
    OUT.write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))
    print(json.dumps(summary, indent=1))
    for r in rows:
        print({key: round(val, 3) for key, val in r.items()})


if __name__ == "__main__":
    main()
