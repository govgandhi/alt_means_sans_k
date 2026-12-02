"""Test the independent-score + rank-cap theory (analysis/ba_turnover_theory.md, last section).

Trains the plain-GD toy (same as toy_lowrank_check.py) and, for each snapshot, predicts
per-node balanced norms from independent per-score GD (rate 2*nu*lr, nu = balanced norm^2
of the exact flat optimum) truncated to rank d. Pass rule is in the theory note.
Output: results/ba_mechanism/toy_meanfield_check.json. Run: python3 scripts/ba_mechanism/toy_meanfield_check.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

n, k, lr, N0 = 300, 5, 0.02, 150_000
SNAPS = [3_000, 10_000, 30_000, 100_000]
JOBS = [(s, z, d) for s in (0, 1, 2) for z in (N0, 4 * N0) for d in (16, 32)]
OUT = Path(__file__).resolve().parents[2] / "results/ba_mechanism/toy_meanfield_check.json"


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
    X0 = np.full((n, n), -np.log(k))
    nu = bal(X0, 1).mean() ** 2
    r = np.random.default_rng(seed + 100)
    U, V = r.normal(0, 0.1, (n, d)), r.normal(0, 0.1, (n, d))
    Xf = X0.copy()
    out = []
    for t in range(1, SNAPS[-1] + 1):
        X = U @ V.T
        R = -Wp * expit(-X) + Wm * expit(X)
        U, V = U - lr * R @ V, V - lr * R.T @ U
        Xf -= 2 * nu * lr * (-Wp * expit(-Xf) + Wm * expit(Xf))
        if t in SNAPS:
            obs, pred = bal(U @ V.T, d), bal(Xf, d)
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
