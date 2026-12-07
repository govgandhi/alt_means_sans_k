"""Spectral-filter measurement (analysis/ba_turnover_theory.md, "Training as a spectral filter").

For toy runs with snapshot vectors (n = 2000, seed 0): corpus noise A = C sigma(-a) - Neg sigma(a),
curvature h = (C + Neg) sigma(a) sigma(-a), linearized target T = A / h, SVD A = P S Q^T, and
target coefficients t_k = P_k^T T Q_k. At each snapshot: flat scores Y = X - (leading singular
component of X), coefficients c_k = P_k^T Y Q_k, filter f_k = c_k / t_k, captured fraction
sum c_k^2 / ||Y||_F^2. tau = E (alpha f - (alpha - 1e-4) f^2 / 2).
Output: results/ba_mechanism/spectral_filter_<tag>.npz and spectral_filter.png
Run: .venv/bin/python -I scripts/ba_mechanism/spectral_filter.py
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_sgns import K, MIN_ALPHA, OUT, counts, degrees, walks  # noqa: E402

N, W, E, SEED = 2000, 10, 5, 0
TAGS = {0.025: "toy_n2000_W10_E5_a0.025_d100_s0", 0.0125: "toy_n2000_W10_E5_a0.0125_d100_s0"}


def corpus_modes(a):
    deg = degrees(N, SEED)
    C, tok = counts(walks(deg, W, np.random.default_rng(9000 + SEED)), N)
    q = tok**0.75 / (tok**0.75).sum()
    Neg = K * np.outer(C.sum(1), q)
    A = C * expit(-a)[None, :] - Neg * expit(a)[None, :]
    h = (C + Neg) * (expit(a) * expit(-a))[None, :]
    P, S, Qt = np.linalg.svd(A)
    T = A / h
    t = np.einsum("ik,ij,kj->k", P, T, Qt)  # t_k = P_k^T T Q_k
    return P, S, Qt, t, deg


def flat_scores(U, V):
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, bt = np.linalg.svd(ru @ rv.T)
    L, R = qu @ a, qv @ bt.T
    return (L[:, 1:] * s[1:]) @ R[:, 1:].T


def main() -> None:
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for alpha, tag in TAGS.items():
        vec, run = np.load(OUT / f"{tag}_vectors.npz"), np.load(OUT / f"{tag}.npz")
        P, S, Qt, t, deg = corpus_modes(vec["opt"])
        f = run["epochs"] / E
        taus = E * (alpha * f - (alpha - MIN_ALPHA) * f**2 / 2)
        c_all, cap = [], []
        for U, V in zip(vec["snapU"].astype(np.float64), vec["snapV"].astype(np.float64)):
            Y = flat_scores(U, V)
            c = np.einsum("ik,ij,kj->k", P, Y, Qt)
            c_all.append(c)
            cap.append(float((c**2).sum() / (Y**2).sum()))
        c_all = np.array(c_all)
        np.savez_compressed(OUT.parent / f"spectral_filter_{tag}.npz", tau=taus, c=c_all, s=S, t=t, captured=np.array(cap))
        top = slice(0, 400)
        for i in range(0, len(taus), max(1, len(taus) // 10)):
            ax[0].scatter(S[top] * taus[i], (c_all[i] / t)[top], s=2, alpha=0.4,
                          color=plt.cm.viridis(i / len(taus)) if alpha == 0.025 else plt.cm.autumn(i / len(taus)))
        ax[1].plot(taus, cap, label=f"α={alpha}")
        ax[2].plot(np.arange(1, 401), np.abs(c_all[-1][top] / t[top]), label=f"α={alpha}, final")
        print(f"alpha {alpha}: s1 {S[0]:.1f}, s100 {S[99]:.1f}; captured fraction final {cap[-1]:.3f}; "
              f"median f (top 100) final {np.median(c_all[-1][:100] / t[:100]):.3f}", flush=True)
    ax[0].set(xscale="log", yscale="symlog", xlabel="s_k · τ", ylabel="f_k = c_k / t_k",
              title="filter per mode (top 400 modes; colour = time; blue-green α=.025, red-yellow α=.0125)")
    ax[1].set(xlabel="τ", ylabel="Σ c_k² / ‖Y‖²", title="fraction of flat scores on corpus-mode diagonal")
    ax[2].set(xlabel="mode k", ylabel="|f_k| at end", yscale="log", title="final filter by mode")
    for a_ in ax[1:]:
        a_.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT.parent / "spectral_filter.png", dpi=120)


if __name__ == "__main__":
    main()
