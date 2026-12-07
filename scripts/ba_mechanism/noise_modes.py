"""Iteration 4 (analysis/ba_turnover_theory.md): growth exponents of corpus-noise modes vs trained spectra.

Seed 0, N = 10^4, W = 10, E = 5, Gensim defaults A. Builds the per-epoch noise gradient
A_ij = C_ij sigma(-s0_j) - k M_i q_j sigma(s0_j) from the Fig. 1(d) corpus (window weights
(6-d)/5; q ~ count^0.75; s0 from theory.py with the run's Gensim counts), takes its top 120
singular values, and computes g_k = s_k * alpha * E / 2. Compares with the singular spectra of
the trained flat-direction scores (saved vectors, alpha 0.025 and 0.0125).
Output: results/ba_mechanism/noise_modes.{png,json}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.sparse.linalg import svds
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/step0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flat_repeat_test import path  # noqa: E402
from theory import scores  # noqa: E402
from train_cell import NestedWalks  # noqa: E402

N, K, WINDOW, E, G_STAR, TOP = 10_000, 5, 5, 5, 3.5, 120


def count_matrix():
    degree = np.load(ROOT / "data/derived/step0/ba_walks_s0.npz")["strength"]
    walks = NestedWalks(degree, 10, 0)
    block = np.random.default_rng(walks.base).choice(N, size=(10 * N, 80), p=walks.p)
    C = np.zeros((N, N), dtype=np.float32)
    for d in range(1, WINDOW + 1):
        w = np.float32((WINDOW + 1 - d) / WINDOW)
        for c, x in ((block[:, :-d], block[:, d:]), (block[:, d:], block[:, :-d])):
            C += w * np.bincount(c.ravel().astype(np.int64) * N + x.ravel(), minlength=N * N).reshape(N, N).astype(np.float32)
    return C


def main() -> None:
    run = np.load(ROOT / "results/step0/runs/ba_A_s0.npz", allow_pickle=True)
    ids = np.array([int(t[1:]) for t in run["tokens"]])
    counts = np.zeros(N)
    counts[ids] = run["counts"]
    s0 = scores(counts, 1e-3, 0.75)
    q = counts**0.75 / (counts**0.75).sum()
    C = count_matrix()
    M = C.sum(1, keepdims=True)
    A = C * expit(-s0)[None, :].astype(np.float32) - (K * M * q[None, :] * expit(s0)[None, :]).astype(np.float32)
    sv = np.sort(svds(A, k=TOP, return_singular_vectors=False))[::-1]
    out = {"top_singular_values": sv[:10].tolist(), "s_99": float(sv[98])}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for alpha, col in [(0.025, "tab:blue"), (0.0125, "tab:red")]:
        g = sv * alpha * E / 2
        z = np.load(path(10, 5, 0, alpha))
        U, V = z["center"].astype(np.float64), z["context"].astype(np.float64)
        qu, ru = np.linalg.qr(U)
        qv, rv = np.linalg.qr(V)
        st = np.linalg.svd(ru @ rv.T, compute_uv=False)
        flat = st[1:]
        n_g = int((g[:99] > G_STAR).sum())
        n_t = int((flat > 0.1 * flat[0]).sum())
        out[str(alpha)] = {"g_top": float(g[0]), "g_99": float(g[98]), "modes_g_above_3.5": n_g,
                           "trained_flat_sv_top": float(flat[0]), "trained_modes_above_10pct": n_t,
                           "trained_flat_sv": flat.tolist()}
        ax[0].plot(np.arange(1, TOP + 1), g, color=col, label=f"α = {alpha}: g_k = s_k·α·E/2 ({n_g}/99 > 3.5)")
        ax[1].plot(np.arange(1, 100), flat / flat[0], color=col, label=f"α = {alpha}: {n_t}/99 modes > 10% of top")
    ax[0].axhline(G_STAR, color="k", ls=":", label="g* = 3.5")
    ax[0].set(xlabel="noise mode k", ylabel="growth exponent g_k (from counts only)", title="P4a: predicted growth exponents")
    ax[1].axhline(0.1, color="k", ls=":")
    ax[1].set(yscale="log", xlabel="trained flat-direction mode", ylabel="singular value / top", title="P4b: trained flat-direction spectra")
    p4a = out["0.025"]["modes_g_above_3.5"] >= 50 and out["0.0125"]["modes_g_above_3.5"] <= 20
    p4b = out["0.025"]["trained_modes_above_10pct"] >= 50 and out["0.0125"]["trained_modes_above_10pct"] <= 20
    out |= {"P4a": bool(p4a), "P4b": bool(p4b), "pass": bool(p4a and p4b)}
    for a in ax:
        a.legend(fontsize=8)
    fig.suptitle(f"It. 4: P4a {'PASS' if p4a else 'FAIL'}, P4b {'PASS' if p4b else 'FAIL'}")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/noise_modes.png", dpi=130)
    (ROOT / "results/ba_mechanism/noise_modes.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("0.025", "0.0125")} |
                     {a: {k: v for k, v in out[a].items() if k != "trained_flat_sv"} for a in ("0.025", "0.0125")}, indent=1))


if __name__ == "__main__":
    main()
