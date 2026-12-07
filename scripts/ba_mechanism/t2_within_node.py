"""T2 (analysis/ba_turnover_theory.md, two-feature section): do hubs whose realized contexts
deviate more from pi have longer vectors, at fixed degree?

For each seed of the N = 10^5 pilot (W = 10, E = 5), regenerate the pilot corpus exactly
(train_cell.NestedWalks) and count, for every node of degree >= 150, its contexts within
5 positions, weighted (6 - distance)/5, the expected Gensim weight under shrink_windows.
Deviation: chi2_i / N = sum_j (C_ij - M_i pi_j)^2 / (M_i pi_j) / N. Its expectation is
the same for all nodes, so it does not affect ranks. Test: partial Spearman of balanced
norm vs chi2 controlling for log degree; pass if > 0 in all 5 seeds.
Output: results/ba_mechanism/t2_within_node.{json,png}
Run: .venv/bin/python -I scripts/ba_mechanism/t2_within_node.py
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import rankdata, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cell import NestedWalks  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
N, W, E, MIN_DEG, WINDOW = 100_000, 10, 5, 150, 5


def chi2_for_hubs(seed):
    degree = np.load(ROOT / f"data/derived/ba_mechanism/degrees_N{N}_s{seed}.npy")
    pi = degree / degree.sum()
    hubs = np.flatnonzero(degree >= MIN_DEG)
    slot = np.full(N, -1)
    slot[hubs] = np.arange(len(hubs))
    C = np.zeros(len(hubs) * N)
    walks = NestedWalks(degree, W, seed)
    rng = np.random.default_rng(walks.base + seed)
    for _ in range(W // walks.chunk):
        block = rng.choice(N, size=(walks.chunk * N, 80), p=walks.p)
        for d in range(1, WINDOW + 1):
            w = (WINDOW + 1 - d) / WINDOW
            for c, x in ((block[:, :-d], block[:, d:]), (block[:, d:], block[:, :-d])):
                s = slot[c.ravel()]
                keep = s >= 0
                C += w * np.bincount(s[keep] * N + x.ravel()[keep], minlength=len(C))
    C = C.reshape(len(hubs), N)
    M = C.sum(1, keepdims=True)
    chi2 = ((C - M * pi) ** 2 / (M * pi)).sum(1) / N
    return hubs, degree[hubs], chi2


def partial_spearman(a, b, c):
    r = lambda x, y: spearmanr(x, y)[0]  # noqa: E731
    rab, rac, rbc = r(a, b), r(a, c), r(b, c)
    return (rab - rac * rbc) / np.sqrt((1 - rac**2) * (1 - rbc**2))


def main() -> None:
    rows, fig, axes = [], *plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    for seed, ax in zip(range(5), axes):
        hubs, deg, chi2 = chi2_for_hubs(seed)
        z = np.load(ROOT / f"results/ba_mechanism/runs/ba_N{N}_W{W}_E{E}_s{seed}.npz")
        norm_by_id = dict(zip(z["ids"], z["balanced_norm"] / z["balanced_norm"].mean()))
        y = np.array([norm_by_id[h] for h in hubs])
        rho = float(partial_spearman(y, chi2, np.log(deg)))
        rows.append({"seed": seed, "hubs": int(len(hubs)), "partial_spearman": rho,
                     "chi2_per_partner_range": [float(chi2.min()), float(chi2.max())]})
        ld = np.log(deg)
        res = lambda v: rankdata(v) - np.polyval(np.polyfit(ld, rankdata(v), 1), ld)  # noqa: E731
        ax.scatter(res(chi2), res(y), s=6, alpha=0.6)
        ax.set(title=f"seed {seed}: partial ρ = {rho:+.2f} ({len(hubs)} hubs)",
               xlabel="context deviation rank | degree")
        print(rows[-1], flush=True)
    axes[0].set_ylabel("norm rank | degree")
    ok = all(r["partial_spearman"] > 0 for r in rows)
    fig.suptitle(f"T2: hubs (degree ≥ {MIN_DEG}), N = 10⁵ pilot — {'PASS' if ok else 'FAIL'} (rule: > 0 in all 5 seeds)")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/t2_within_node.png", dpi=130)
    (ROOT / "results/ba_mechanism/t2_within_node.json").write_text(json.dumps({"pass": ok, "rows": rows}, indent=1))
    print("T2", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
