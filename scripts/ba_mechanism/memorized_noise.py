"""It. 7' and It. 8' (analysis/ba_turnover_theory.md): fully memorized flat norm S_i, and o_i^2 vs S_i.

S_i: linearize each entry's loss at s0, h_ij = r_i c_j, standardize the noise gradient
Z = D_r^{-1/2} A D_c^{-1/2}, take its rank-99 SVD, map back Y* = D_r^{-1/2}[Z]_99 D_c^{-1/2},
and take squared row norms of Y*'s balanced left factor. Seed-0 Fig. 1(d) corpus, W = 10 and 50.
o_i^2: the flat part of trained balanced vectors (alpha .0125 E 10, and alpha .025 E 5; W = 10).
Usage: memorized_noise.py s   (compute and cache S)  |  memorized_noise.py test
Output: results/ba_mechanism/memorized_noise_S.npz, memorized_noise.{png,json}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.sparse.linalg import svds
from scipy.special import expit
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/step0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flat_directions import balanced  # noqa: E402
from flat_repeat_test import path  # noqa: E402
from theory import scores  # noqa: E402
from train_cell import NestedWalks  # noqa: E402

N, K, WINDOW, RANK = 10_000, 5, 5, 99
CACHE = ROOT / "results/ba_mechanism/memorized_noise_S.npz"


def counts(W):
    degree = np.load(ROOT / "data/derived/step0/ba_walks_s0.npz")["strength"]
    walks = NestedWalks(degree, W, 0)
    rng = np.random.default_rng(walks.base)
    C = np.zeros(N * N, dtype=np.float32)
    for _ in range(W // walks.chunk):
        block = rng.choice(N, size=(walks.chunk * N, 80), p=walks.p).astype(np.int64)
        for d in range(1, WINDOW + 1):
            w = (WINDOW + 1 - d) / WINDOW
            for c, x in ((block[:, :-d], block[:, d:]), (block[:, d:], block[:, :-d])):
                C += (w * np.bincount(c.ravel() * N + x.ravel(), minlength=N * N)).astype(np.float32)
    return C.reshape(N, N), degree


def S_for(W):
    run = np.load(ROOT / "results/step0/runs/ba_A_s0.npz", allow_pickle=True)
    cnt = np.zeros(N)
    cnt[[int(t[1:]) for t in run["tokens"]]] = run["counts"]
    s0 = scores(cnt, 1e-3, 0.75)
    q = cnt**0.75 / (cnt**0.75).sum()
    C, degree = counts(W)
    M = C.sum(1).astype(np.float64)
    sig, sigm = expit(s0), expit(-s0)
    A = C * sigm[None, :].astype(np.float32) - (K * np.outer(M, q * sig)).astype(np.float32)
    r = M
    c = K * q * (1 + np.exp(s0)) * sig * sigm
    Z = A / np.sqrt(r)[:, None].astype(np.float32) / np.sqrt(c)[None, :].astype(np.float32)
    P, s, Qt = svds(Z, k=RANK)
    L = P / np.sqrt(r)[:, None]
    Rt = Qt.T / np.sqrt(c)[:, None]
    ql, rl = np.linalg.qr(L)
    qr_, rr = np.linalg.qr(Rt)
    a, sv, _ = np.linalg.svd(rl @ np.diag(s) @ rr.T)
    Ub = ql @ a * np.sqrt(sv)
    return (Ub**2).sum(1), degree


def compute_S():
    out = {}
    for W in (10, 50):
        S, degree = S_for(W)
        out[f"S_W{W}"] = S
        out["degree"] = degree
        print(f"W={W}: S median {np.median(S):.3f}, range {S.min():.3f}-{S.max():.3f}", flush=True)
    np.savez_compressed(CACHE, **out)


def flat_sq(alpha, E):
    z = np.load(path(10, E, 0, alpha))
    Ub = balanced(z["center"].astype(np.float64), z["context"].astype(np.float64))
    o2 = np.zeros(N)
    o2[z["ids"]] = (Ub[:, 1:] ** 2).sum(1)
    return o2


def test():
    c = np.load(CACHE)
    S, S50, deg = c["S_W10"], c["S_W50"], c["degree"]
    res, fig = {}, plt.figure(figsize=(14, 5))
    ax0 = fig.add_subplot(1, 2, 1)
    for Sx, lab, col in ((S, "W = 10", "tab:blue"), (S50, "W = 50", "tab:purple")):
        e = np.unique(np.round(np.logspace(np.log10(5), np.log10(deg.max()), 25)))
        sel = [(deg >= a) & (deg < b) for a, b in zip(e[:-1], e[1:])]
        sel = [s for s in sel if s.sum() >= 20]
        ax0.plot([np.exp(np.log(deg[s]).mean()) for s in sel], [np.median(Sx[s]) for s in sel], "o-", color=col, label=f"S_i, {lab}")
    ax0.set(xscale="log", yscale="log", xlabel="degree", ylabel="S_i (predicted fully memorized o²)", title="It. 7′: S_i vs degree")
    ax1 = fig.add_subplot(1, 2, 2)
    verdicts = {}
    for (alpha, E), col in (((0.0125, 10), "tab:green"), ((0.025, 5), "tab:blue")):
        o2 = flat_sq(alpha, E)
        rho = float(spearmanr(o2, S)[0])
        order = np.argsort(S)
        groups = np.array_split(order, 20)
        ms, mo = np.array([np.median(S[g]) for g in groups]), np.array([np.median(o2[g]) for g in groups])
        slope = float(np.polyfit(np.log(ms), np.log(mo), 1)[0])
        ok = rho >= 0.7 and 0.7 <= slope <= 1.3
        verdicts[(alpha, E)] = ok
        res[f"alpha{alpha}_E{E}"] = {"spearman": rho, "slope": slope, "pass": bool(ok),
                                      "median_o2_over_S": float(np.median(o2 / S))}
        ax1.scatter(S, o2, s=2, alpha=0.1, color=col)
        ax1.plot(ms, mo, "o-", color=col, label=f"α={alpha}, E={E}: ρ={rho:.2f}, slope {slope:.2f}")
    lim = [S.min(), S.max()]
    ax1.plot(lim, lim, "k:", label="o² = S (full memorization)")
    ax1.set(xscale="log", yscale="log", xlabel="S_i", ylabel="trained o_i² (flat directions)", title="It. 8′: o² vs S")
    ax0.legend(fontsize=8)
    ax1.legend(fontsize=8)
    v = "PASS" if verdicts[(0.0125, 10)] else "FAIL"
    fig.suptitle(f"It. 7′/8′ (seed 0, N = 10⁴): saturated case (α=.0125, E=10) {v}; α=.025, E=5 {'PASS' if verdicts[(0.025, 5)] else 'FAIL'}")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/memorized_noise.png", dpi=130)
    res["S_median_W10"], res["S_median_W50"] = float(np.median(S)), float(np.median(S50))
    (ROOT / "results/ba_mechanism/memorized_noise.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    compute_S() if sys.argv[1] == "s" else test()
