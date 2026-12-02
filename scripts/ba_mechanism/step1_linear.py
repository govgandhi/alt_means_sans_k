"""Step 1 (analysis/ba_turnover_theory.md): exact linear-regime prediction of the flat part.

Recomputes the toy's corpus (toy_sgns.degrees/walks/counts, same seed), the noise matrix
A_ij = C_ij sigma(-a_j) - Neg_ij sigma(a_j) at the toy's optimum a, and its SVD A = P S Q^T.
From the toy's own init U0 and V(0) = 0: U(tau) = P cosh(S tau) P^T U0, V(tau) = Q sinh(S tau) P^T U0.
Predicted o_i^2 = squared rows of the balanced left factor of U V^T, at each toy snapshot's
tau = E (alpha f - (alpha - 1e-4) f^2 / 2). Compared node by node with the toy's o_i^2.
Usage: .venv/bin/python -I scripts/ba_mechanism/step1_linear.py [tag]
Output: results/ba_mechanism/step1_linear.{png,json}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_sgns import K, MIN_ALPHA, OUT, counts, degrees, walks  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "toy_n2000_W10_E5_a0.025_d100_s0"
KEY = sys.argv[2] if len(sys.argv) > 2 else "o2"  # "o2_sv" = leading-singular-direction measure (Step 1 fix)
N, W, E, ALPHA, SEED = 2000, 10, 5, 0.025, 0


def balanced_rows_sq(L, R):
    ql, rl = np.linalg.qr(L)
    qr_, rr = np.linalg.qr(R)
    a, s, _ = np.linalg.svd(rl @ rr.T)
    return ((ql @ a * np.sqrt(s)) ** 2).sum(1)


def main() -> None:
    run, vec = np.load(OUT / f"{TAG}.npz"), np.load(OUT / f"{TAG}_vectors.npz")
    deg = degrees(N, SEED)
    C, tok = counts(walks(deg, W, np.random.default_rng(9000 + SEED)), N)
    a, U0 = vec["opt"], vec["U0"].astype(np.float64)
    q = tok**0.75 / (tok**0.75).sum()
    Neg = K * np.outer(C.sum(1), q)
    A = C * expit(-a)[None, :] - Neg * expit(a)[None, :]
    P, S, Qt = np.linalg.svd(A)
    PtU0 = P.T @ U0
    f = run["epochs"] / E
    taus = E * (ALPHA * f - (ALPHA - MIN_ALPHA) * f**2 / 2)
    rows, keep = [], []
    for i, tau in enumerate(taus):
        x = np.clip(S * tau, 0, 700)
        pred = balanced_rows_sq(P @ (np.cosh(x)[:, None] * PtU0), Qt.T @ (np.sinh(x)[:, None] * PtU0))
        toy = run[KEY][i]
        m = np.median(pred)
        rows.append({"tau": float(tau), "pred_median": float(m), "toy_median": float(np.median(toy)),
                     "spearman": float(spearmanr(pred, toy)[0]), "ratio_median": float(np.median(toy / pred))})
        if 1e-3 <= m <= 0.1:
            keep.append(rows[-1])
    ok = [r["spearman"] >= 0.7 and 0.5 <= r["ratio_median"] <= 2 for r in keep]
    verdict = "PASS" if keep and np.mean(ok) >= 0.8 else "FAIL"
    out = {"s_top5": S[:5].tolist(), "s_100": float(S[99]), "linear_regime_snapshots": len(keep),
           "share_passing": float(np.mean(ok)) if keep else None, "verdict": verdict, "rows": rows}
    (OUT.parent / f"step1_linear_{KEY}.json").write_text(json.dumps(out, indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    t = np.array([r["tau"] for r in rows])
    ax[0].plot(t, [r["toy_median"] for r in rows], "o-", ms=2, label="toy median o²")
    ax[0].plot(t, [r["pred_median"] for r in rows], "-", label="linear prediction median o²")
    ax[0].axhspan(1e-3, 0.1, color="0.9", label="scored range")
    ax[0].set(yscale="log", xlabel="τ = ∫η", ylabel="median o²", title=f"Step 1 {verdict}: medians over τ")
    ax[0].set_ylim(1e-6, 1e3)
    ax[1].plot(t, [r["spearman"] for r in rows], label="node-by-node Spearman")
    ax[1].plot(t, np.log10([max(r["ratio_median"], 1e-12) for r in rows]), label="log10 median toy/pred")
    ax[1].set(xlabel="τ", title="agreement over training")
    for a_ in ax:
        a_.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT.parent / f"step1_linear_{KEY}.png", dpi=130)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for r in rows[:: max(1, len(rows) // 25)]:
        print(r)


if __name__ == "__main__":
    main()
