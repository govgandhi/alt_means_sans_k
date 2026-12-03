"""Test the bowl-approximation ratio law on plain full-batch gradient descent.

Theory: analysis/ba_turnover_theory.md. Expected (Chung-Lu) graph, n nodes, window 1,
k negatives, noise pi. Finite corpora of N, 4N and 16N positive pairs (nested), plus the
exact expected loss (N = infinity). For each graph seed: same init and same iterations
for every corpus size. Prediction per degree bin at every snapshot:
    (n2_N - n2_inf) / (n2_4N - n2_inf) = 4,   (n2_4N - n2_inf) / (n2_16N - n2_inf) = 4,
where n2 is the bin mean of the squared balanced center norm.
Pass rule (same as the Gensim protocol): median ratio over bins within [0.75, 1.33] x 4.
Inputs: none. Output: results/ba_mechanism/toy_ratio_check.json.
Run: python3 scripts/ba_mechanism/toy_ratio_check.py   (seeded; ~2 min with 12 processes)
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

n, d, k, lr, N0 = 300, 16, 5, 0.02, 150_000
SNAPS = [1_000, 3_000, 10_000, 30_000]
SIZES = [N0, 4 * N0, 16 * N0, None]
SEEDS = [0, 1, 2]
OUT = Path(__file__).resolve().parents[2] / "results/ba_mechanism/toy_ratio_check.json"


def weights(seed: int, size: int | None):
    rng = np.random.default_rng(seed)
    w = 2 * (1 - rng.random(n)) ** (-1 / 1.5)
    pi = w / w.sum()
    if size is None:
        return w, n * np.outer(pi, pi), k * n * np.outer(pi, pi)
    pairs = np.random.default_rng(1000 + seed).choice(n * n, size=size, p=np.outer(pi, pi).ravel())
    C = np.bincount(pairs, minlength=n * n).reshape(n, n)
    return w, n * C / size, k * n * np.outer(C.sum(1) / size, pi)


def run(job):
    seed, size = job
    w, Wp, Wm = weights(seed, size)
    r = np.random.default_rng(seed + 100)
    U, V = r.normal(0, 0.1, (n, d)), r.normal(0, 0.1, (n, d))
    out = {}
    for t in range(1, SNAPS[-1] + 1):
        X = U @ V.T
        R = -Wp * expit(-X) + Wm * expit(X)
        U, V = U - lr * R @ V, V - lr * R.T @ U
        if t in SNAPS:
            P, S, _ = np.linalg.svd(U @ V.T)
            out[t] = (np.linalg.norm(P * np.sqrt(S), axis=1) ** 2).tolist()
    return seed, size, w.tolist(), out


def main() -> None:
    jobs = [(s, z) for s in SEEDS for z in SIZES]
    with ProcessPoolExecutor(12) as ex:
        res = {(s, z): (w, o) for s, z, w, o in ex.map(run, jobs)}
    report = {"prediction": 4.0, "pass_band": [3.0, 5.32], "rows": []}
    for s in SEEDS:
        w = np.log(res[(s, None)][0])
        edges = np.quantile(w, np.linspace(0, 1, 7))
        b = np.clip(np.digitize(w, edges[1:-1]), 0, 5)
        for t in SNAPS:
            m = {z: np.array([np.mean(np.array(res[(s, z)][1][t])[b == i]) for i in range(6)]) for z in SIZES}
            ex = {z: m[z] - m[None] for z in SIZES[:3]}
            r1, r2 = ex[SIZES[0]] / ex[SIZES[1]], ex[SIZES[1]] / ex[SIZES[2]]
            report["rows"].append({"seed": s, "t": t, "ratio_N_4N": r1.round(2).tolist(),
                                   "ratio_4N_16N": r2.round(2).tolist(),
                                   "median": [float(np.median(r1)), float(np.median(r2))],
                                   "excess_N": ex[SIZES[0]].round(4).tolist()})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))
    for row in report["rows"]:
        print(row["seed"], row["t"], np.round(row["median"], 2), row["ratio_N_4N"], row["excess_N"])


if __name__ == "__main__":
    main()
