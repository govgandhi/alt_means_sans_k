"""Diagnosis (post hoc, not a test): does the norm curve line up across N on coverage or k/N?

Coverage of node i = expected fraction of the N nodes seen at least once as i's context:
    cov_i = (1/N) sum_j [1 - exp(-m_i pi_j)],   m_i = 6 * count_i * E
(count_i = Gensim per-epoch count; about 6 contexts per token under window 5 with shrink_windows;
pi = degree share). Compares N = 10^4 (results/step0/runs/ba_A_s*.npz, W = 10, E = 5) with the
N = 10^5 pilot (results/ba_mechanism/runs/ba_N100000_W10_E5_s*.npz). Also reports max degree / N.
Output: results/ba_mechanism/coverage_diagnosis.png
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
E, CTX = 5, 6


def load(N):
    out = []
    for s in range(5):
        if N == 10_000:
            z = np.load(ROOT / f"results/step0/runs/ba_A_s{s}.npz")
            deg_all = np.load(ROOT / f"data/derived/step0/ba_walks_s{s}.npz")["strength"]
            deg = z["x"]
        else:
            z = np.load(ROOT / f"results/ba_mechanism/runs/ba_N{N}_W10_E5_s{s}.npz")
            deg_all = np.load(ROOT / f"data/derived/ba_mechanism/degrees_N{N}_s{s}.npy")
            deg = z["degree"]
        pi = deg_all / deg_all.sum()
        m = CTX * z["counts"].astype(float) * E
        grid = np.geomspace(m.min(), m.max(), 400)
        cov_grid = np.array([np.mean(1 - np.exp(-g * pi)) for g in grid])
        cov = np.interp(m, grid, cov_grid)
        out.append((deg, cov, z["balanced_norm"] / z["balanced_norm"].mean(), deg_all.max() / N))
    return out


def binned(x, y, lo, width=0.125, min_n=20):
    b = np.floor((np.log10(x) - lo) / width).astype(int)
    keep = [k for k in np.unique(b) if (b == k).sum() >= min_n]
    return np.array([10 ** np.log10(x[b == k]).mean() for k in keep]), np.array([y[b == k].mean() for k in keep])


fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for N, c in [(10_000, "tab:blue"), (100_000, "tab:orange")]:
    runs = load(N)
    deg = np.concatenate([r[0] for r in runs])
    cov = np.concatenate([r[1] for r in runs])
    y = np.concatenate([r[2] for r in runs])
    print(f"N={N}: max degree/N = {np.mean([r[3] for r in runs]):.4f}; coverage range {cov.min():.3f}-{cov.max():.3f}; "
          f"coverage at degree~60: {np.median(cov[(deg > 50) & (deg < 70)]):.3f}")
    ax[0].plot(*binned(deg, y, np.log10(5), min_n=100), "o-", color=c, ms=3, label=f"N = {N:,}")
    ax[0].scatter(deg[deg > 150], y[deg > 150], s=3, color=c, alpha=0.3)
    ax[1].plot(*binned(cov, y, np.log10(cov.min()), width=0.05, min_n=100), "o-", color=c, ms=3, label=f"N = {N:,}")
    ax[1].scatter(cov[deg > 150], y[deg > 150], s=3, color=c, alpha=0.3)
    ax[2].plot(*binned(deg / N, y, np.log10(5 / N), min_n=100), "o-", color=c, ms=3, label=f"N = {N:,}")
    ax[2].scatter(deg[deg > 150] / N, y[deg > 150], s=3, color=c, alpha=0.3)
ax[0].set(xscale="log", xlabel="degree", ylabel="balanced norm / mean", title="vs degree (dots: individual nodes, degree > 150)")
ax[1].set(xscale="log", xlabel="coverage: expected fraction of network seen as context", title="vs coverage")
ax[2].set(xscale="log", xlabel="relative degree k / N", title="vs relative degree")
for a in ax:
    a.legend()
fig.tight_layout()
fig.savefig(ROOT / "results/ba_mechanism/coverage_diagnosis.png", dpi=130)
