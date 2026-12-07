"""Test version 3, coupled scores and norms (analysis/ba_turnover_theory.md).

Trains the plain-GD toy and, alongside it, the closed system
X_ij -= lr (a_i + b_j) R_ij,  a_i -= 2 lr sum_j R_ij X_ij,  b_j -= 2 lr sum_i R_ij X_ij,
from X = 0, a = b = 0.01 d. Predicted norm sqrt(a_i) vs trained raw norm. Pass rule in the note.
Output: results/ba_mechanism/toy_coupled_check.json. Run: python3 scripts/ba_mechanism/toy_coupled_check.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

n, k, lr, N0 = 300, 5, 0.02, 150_000
SNAPS = [300, 1_000, 3_000, 10_000, 30_000, 100_000]
JOBS = [(s, z, d) for s in (0, 1, 2) for z in (N0, 4 * N0) for d in (16, 32)]
OUT = Path(__file__).resolve().parents[2] / "results/ba_mechanism/toy_coupled_check.json"


def setup(seed, size):
    w = 2 * (1 - np.random.default_rng(seed).random(n)) ** (-1 / 1.5)
    pi = w / w.sum()
    pairs = np.random.default_rng(1000 + seed).choice(n * n, size=size, p=np.outer(pi, pi).ravel())
    C = np.bincount(pairs, minlength=n * n).reshape(n, n)
    return n * C / size, k * n * np.outer(C.sum(1) / size, pi)


def bal(X, d):
    P, S, _ = np.linalg.svd(X)
    return np.linalg.norm(P[:, :d] * np.sqrt(S[:d]), axis=1)


def run(job):
    seed, size, d = job
    Wp, Wm = setup(seed, size)
    r = np.random.default_rng(seed + 100)
    U, V = r.normal(0, 0.1, (n, d)), r.normal(0, 0.1, (n, d))
    Xf, a, b = np.zeros((n, n)), np.full(n, 0.01 * d), np.full(n, 0.01 * d)
    out = []
    for t in range(1, SNAPS[-1] + 1):
        X = U @ V.T
        R = -Wp * expit(-X) + Wm * expit(X)
        U, V = U - lr * R @ V, V - lr * R.T @ U
        Rf = -Wp * expit(-Xf) + Wm * expit(Xf)
        RX = Rf * Xf
        Xf, a, b = Xf - lr * (a[:, None] + b[None, :]) * Rf, a - 2 * lr * RX.sum(1), b - 2 * lr * RX.sum(0)
        if t in SNAPS:
            obs, pred = np.linalg.norm(U, axis=1), np.sqrt(np.clip(a, 0, None))
            out.append({"seed": seed, "N": size, "d": d, "t": t,
                        "spearman": float(spearmanr(obs, pred)[0]),
                        "median_rel_err": float(np.median(np.abs(pred / obs - 1))),
                        "obs_mean": float(obs.mean()), "pred_mean": float(pred.mean())})
    return out


def main() -> None:
    with ProcessPoolExecutor(12) as ex:
        rows = [r for res in ex.map(run, JOBS) for r in res]
    for r in rows:
        r["pass"] = r["spearman"] >= 0.9 and r["median_rel_err"] <= 0.15
    share = float(np.mean([r["pass"] for r in rows]))
    OUT.write_text(json.dumps({"share_pass": share, "theory_pass": share >= 0.8, "rows": rows}, indent=1))
    print(f"share of conditions passing: {share:.2f}")
    for r in rows:
        print(r["seed"], r["N"], r["d"], r["t"], round(r["spearman"], 3), round(r["median_rel_err"], 3),
              round(r["obs_mean"], 2), round(r["pred_mean"], 2), r["pass"])


if __name__ == "__main__":
    main()
