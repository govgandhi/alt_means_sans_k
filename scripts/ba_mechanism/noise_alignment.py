"""Iteration 3 (analysis/ba_turnover_theory.md): do flat-direction scores align with corpus count noise?

Seed 0, N = 10^4. For (W, E) in {(10, 5), (50, 1)}: regenerate the corpus (train_cell.NestedWalks),
count window-weighted contexts for 1,000 rows sampled evenly in log-degree, standardize
z_ij = (C_ij - M_i q_j)/sqrt(M_i q_j), and correlate each row with X_perp = U_bal[:,1:] V_bal[:,1:]^T.
Output: results/ba_mechanism/noise_alignment.{png,json}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flat_repeat_test import ROOT, path  # noqa: E402
from train_cell import NestedWalks  # noqa: E402

N, WINDOW, ROWS = 10_000, 5, 1_000


def balanced_both(U, V):
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, bt = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s), qv @ bt.T * np.sqrt(s)


def counts(rows, W):
    degree = np.load(ROOT / "data/derived/step0/ba_walks_s0.npz")["strength"]
    slot = np.full(N, -1)
    slot[rows] = np.arange(len(rows))
    C = np.zeros(len(rows) * N)
    tok = np.zeros(N)
    walks = NestedWalks(degree, W, 0)
    rng = np.random.default_rng(walks.base)
    for _ in range(W // walks.chunk):
        block = rng.choice(N, size=(walks.chunk * N, 80), p=walks.p)
        tok += np.bincount(block.ravel(), minlength=N)
        for d in range(1, WINDOW + 1):
            w = (WINDOW + 1 - d) / WINDOW
            for c, x in ((block[:, :-d], block[:, d:]), (block[:, d:], block[:, :-d])):
                s = slot[c.ravel()]
                keep = s >= 0
                C += w * np.bincount(s[keep] * N + x.ravel()[keep], minlength=len(C))
    return C.reshape(len(rows), N), tok


def main() -> None:
    z0 = np.load(path(10, 5, 0))
    deg = np.load(ROOT / "data/derived/step0/ba_walks_s0.npz")["strength"]
    order = np.argsort(deg, kind="stable")
    q = np.linspace(0, 1, ROWS)
    rows = np.unique(order[np.clip((np.searchsorted(np.sort(np.log(deg)), np.quantile(np.log(np.unique(deg)), q))), 0, N - 1)])
    rng = np.random.default_rng(0)
    if len(rows) < ROWS:
        extra = rng.choice(np.setdiff1d(np.arange(N), rows), ROWS - len(rows), replace=False)
        rows = np.concatenate([rows, extra])
    out, fig = {}, plt.figure(figsize=(7, 4.5))
    for (W, E), col in [((10, 5), "tab:red"), ((50, 1), "tab:purple")]:
        z = np.load(path(W, E, 0))
        pos = {t: i for i, t in enumerate(z["ids"])}
        Ub, Vb = balanced_both(z["center"].astype(np.float64), z["context"].astype(np.float64))
        C, tok = counts(rows, W)
        qj = tok / tok.sum()
        M = C.sum(1, keepdims=True)
        Z = (C - M * qj) / np.sqrt(M * qj)
        cols = np.array([pos[j] for j in range(N)])
        r = []
        for a, i in enumerate(rows):
            x = Ub[pos[i], 1:] @ Vb[cols, 1:].T
            r.append(np.corrcoef(x, Z[a])[0, 1])
        r = np.array(r)
        out[f"W{W}_E{E}"] = {"median_r": float(np.median(r)), "q10_q90": np.percentile(r, [10, 90]).tolist()}
        plt.scatter(deg[rows], r, s=5, color=col, alpha=0.5, label=f"W={W}, E={E}: median r {np.median(r):.3f}")
    ok = out["W10_E5"]["median_r"] >= 0.10 and out["W10_E5"]["median_r"] >= 2 * out["W50_E1"]["median_r"]
    fail = out["W10_E5"]["median_r"] < 0.05
    out["verdict"] = "PASS" if ok else "FAIL" if fail else "INCONCLUSIVE"
    plt.xscale("log")
    plt.xlabel("degree")
    plt.ylabel("row correlation: flat-direction scores vs count residual")
    plt.title(f"It. 3 (seed 0): {out['verdict']}")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(ROOT / "results/ba_mechanism/noise_alignment.png", dpi=130)
    (ROOT / "results/ba_mechanism/noise_alignment.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
