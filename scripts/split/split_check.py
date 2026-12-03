"""Stage 1, Step 1 (analysis/structure_noise_split.md): is the structure + noise split real?

Uses the 5 existing expected-DCSBM runs (results/split/dcsbm_vec_s{0..4}.npz) and the exact theory
(results/split/dcsbm_theory.npz); no training. Computes
  - data-driven split: cross-run Gram estimate G = sum_{m != m'} X_m X_m'^T / (M(M-1)), X_m = U_m V_m^T;
    reproducible norm^2 r_i = [G_+^{1/2}]_ii (rules D1-D4);
  - theory split in score space, X_s = P_Z X P_C (D5);
  - random-subspace null;
  - planted trap: 1.1x theory structure + reproducible signal outside the theory row space + each run's
    real trained remainder (T1-T3).
Output: results/split/split_check.{json,png}
Run: .venv/bin/python -I scripts/split/split_check.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/split"
SEEDS, K = range(5), 3


def balanced(U, V):
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, bt = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s), qv @ bt.T * np.sqrt(s)


def cross_gram(runs):
    """Positive square root of the cross-run Gram estimate, as (eigvecs N x r, sqrt-eigvals)."""
    M = len(runs)
    Uc = np.hstack([u for u, _ in runs])
    Q, Rq = np.linalg.qr(Uc)
    d = runs[0][0].shape[1]
    B = np.zeros((M * d, M * d))
    for i, (_, vi) in enumerate(runs):
        for j, (_, vj) in enumerate(runs):
            if i != j:
                B[i * d:(i + 1) * d, j * d:(j + 1) * d] = vi.T @ vj
    core = Rq @ B @ Rq.T / (M * (M - 1))
    lam, W = np.linalg.eigh((core + core.T) / 2)
    return Q @ W, np.sqrt(np.clip(lam, 0, None)), float(-lam[lam < 0].sum() / np.abs(lam).sum())


def score_split_norms(U, V, g, n, Bc):
    """Block norms of the balanced factor of P_Z (U V^T) P_C."""
    Zu = np.array([U[g == a].mean(0) for a in range(K)])
    Ab = Zu @ (V.T @ Bc)
    core = np.sqrt(n)[:, None] * (Ab @ Ab.T) * np.sqrt(n)[None, :]
    lam, W = np.linalg.eigh(core)
    half = (W * np.sqrt(np.clip(lam, 0, None))) @ W.T
    return np.sqrt(np.diag(half) / n)


def bins(deg, nmin=50):
    e = np.logspace(np.log10(deg.min()), np.log10(deg.max()) + 1e-9, 16)
    out = [(deg >= lo) & (deg < hi) for lo, hi in zip(e[:-1], e[1:])]
    return [b for b in out if b.sum() >= nmin]


def analyse(runs, g, n, deg, Zt, Bc):
    QW, sl, negfrac = cross_gram(runs)
    r = (QW**2) @ sl
    inside = ((Zt.T @ QW) ** 2) @ sl
    outside_mean = (r.sum() - inside.sum()) / len(r)
    blockgram = (Zt.T @ (QW * sl)) @ (QW.T @ Zt) / np.sqrt(np.outer(n, n))
    run_specific = np.mean([(u**2).sum(1) for u, _ in runs], axis=0) - r
    split = np.mean([score_split_norms(u, v, g, n, Bc) for u, v in runs], axis=0)
    return dict(r=r, outside_mean=outside_mean, blockgram=blockgram, run_specific=run_specific,
                score_split=split, neg_eig_frac=negfrac)


def main() -> None:
    t = np.load(OUT / "dcsbm_theory.npz")
    g, R, q, n_a, cos_th, deg = t["g"], t["R"], t["q"], t["n_a"], t["cos"], t["degree"]
    N = len(g)
    n = np.bincount(g, minlength=K).astype(float)
    Zt = np.zeros((N, K))
    Zt[np.arange(N), g] = 1 / np.sqrt(n[g])
    Bc = np.linalg.qr(R.T)[0]
    Us, S, Vst = np.linalg.svd(np.sqrt(n)[:, None] * R, full_matrices=False)
    Uth, Vth = (Zt @ Us) * np.sqrt(S), Vst.T * np.sqrt(S)
    th_check = score_split_norms(Uth, Vth, g, n, Bc)

    runs, fits = [], []
    for s in SEEDS:
        z = np.load(OUT / f"dcsbm_vec_s{s}.npz")
        U, V = np.empty((N, z["U"].shape[1])), np.empty((N, z["U"].shape[1]))
        U[z["ids"]], V[z["ids"]] = z["U"], z["V"]
        Ub, Vb = balanced(U, V)
        runs.append((Ub, Vb))
        w = np.sqrt(q)[:, None]
        Cfit = np.array([np.linalg.lstsq(Vb * w, R[a] * w[:, 0], rcond=None)[0] for a in range(K)])
        fits.append(np.linalg.qr(Cfit.T, mode="complete")[0])

    real = analyse(runs, g, n, deg, Zt, Bc)
    res = {"theory_n_a": n_a.tolist(), "score_split_on_theory_itself": th_check.tolist(),
           "neg_eig_frac": real["neg_eig_frac"]}
    ok = {"D1": True, "D3": True}
    for a in range(K):
        sel = g == a
        bb = bins(deg[sel])
        med = np.array([np.median(np.sqrt(real["r"][sel][b])) for b in bb])
        d1 = bool(np.all(np.abs(med / n_a[a] - 1) <= 0.02) and med.max() - med.min() <= 0.02 * n_a[a])
        rho = float(spearmanr(real["run_specific"][sel], deg[sel])[0])
        ok["D1"] &= d1
        ok["D3"] &= rho > 0.5
        res[f"block{a}"] = {"k": [float(np.exp(np.log(deg[sel][b]).mean())) for b in bb], "repro_norm_median": med.tolist(),
                            "D1": d1, "spearman_run_specific_deg": rho, "score_split_norm": float(real["score_split"][a])}
    bg = real["blockgram"]
    cos_rep = bg / np.sqrt(np.outer(np.diag(bg), np.diag(bg)))
    ok["D2"] = bool(np.all(np.abs(cos_rep - cos_th) <= 0.01))
    frac = real["outside_mean"] / np.mean(n_a[g] ** 2)
    ok["D4"] = bool(frac <= 0.02)
    old = json.loads((OUT / "dcsbm_eval.json").read_text())
    old_med = np.array([np.mean(old[f"block{a}"]["structural_median_by_bin"]) for a in range(K)])
    d1_med = np.array([np.median(res[f"block{a}"]["repro_norm_median"]) for a in range(K)])
    ok["D5"] = bool(np.all(np.abs(real["score_split"] / old_med - 1) <= 0.01) and np.all(np.abs(real["score_split"] / d1_med - 1) <= 0.01))
    rng = np.random.default_rng(0)
    null = np.mean([np.mean(((u @ np.linalg.qr(rng.standard_normal((u.shape[1], K)))[0]) ** 2).sum(1))
                    for u, _ in runs for _ in range(100)])
    ok["null"] = bool(np.mean(real["score_split"][g] ** 2) >= 10 * null)
    res |= {"repro_cos": cos_rep.tolist(), "theory_cos": cos_th.tolist(), "outside_frac": float(frac),
            "old_split_block_means": old_med.tolist(), "random_subspace_norm2": float(null),
            "score_split_norm2_mean": float(np.mean(real["score_split"][g] ** 2))}

    # planted trap
    prng = np.random.default_rng(1)
    E0 = prng.standard_normal((N, 3))
    E0 /= np.linalg.norm(E0, axis=1, keepdims=True)
    E0 *= (np.log(deg) - np.log(deg).min() + 0.5)[:, None]
    for a in range(K):
        E0[g == a] -= E0[g == a].mean(0)
    F0 = prng.standard_normal((N, 3))
    F0 -= Vth @ np.linalg.lstsq(Vth, F0, rcond=None)[0]
    E, F = balanced(E0, F0)
    c = np.sqrt(0.1 * np.mean(n_a[g] ** 2) / np.mean((E**2).sum(1)))
    E, F = E * c, F * c
    truth = 1.21 * n_a[g] ** 2 + (E**2).sum(1)
    planted = [(np.hstack([1.1 * Uth, E, Ub @ Qf[:, K:]]), np.hstack([1.1 * Vth, F, Vb @ Qf[:, K:]]))
               for (Ub, Vb), Qf in zip(runs, fits)]
    pl = analyse(planted, g, n, deg, Zt, Bc)
    ratio = [float(np.median(pl["r"][b] / truth[b])) for b in bins(deg)]
    pfrac = pl["outside_mean"] / np.mean(1.21 * n_a[g] ** 2)
    ok["T1"] = bool(np.all(np.abs(pl["score_split"] / (1.1 * n_a) - 1) <= 0.01))
    ok["T2"] = bool(np.all(np.abs(np.array(ratio) - 1) <= 0.05))
    ok["T3"] = bool(0.066 <= pfrac <= 0.10)
    res["planted"] = {"score_split_norm": pl["score_split"].tolist(), "target_1.1n_a": (1.1 * n_a).tolist(),
                      "repro_over_truth_by_bin": ratio, "outside_frac": float(pfrac), "outside_frac_truth": 0.1 / 1.21}
    res["verdicts"] = ok
    (OUT / "split_check.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    cols = ["tab:blue", "tab:orange", "tab:green"]
    for a in range(K):
        sel = g == a
        bb = bins(deg[sel])
        kk = res[f"block{a}"]["k"]
        ax[0].plot(kk, res[f"block{a}"]["repro_norm_median"], "o-", color=cols[a], label=f"block {a}: reproducible (no theory)")
        ax[0].plot(kk, [np.median(np.sqrt(np.mean([(u[sel][b] ** 2).sum(1) for u, _ in runs], 0))) for b in bb], "s:", color=cols[a], alpha=.6)
        ax[0].axhline(n_a[a], color=cols[a], ls="--", lw=1)
        ax[1].plot(kk, [np.median(real["run_specific"][sel][b]) for b in bb], "o-", color=cols[a], label=f"block {a}")
    ax[0].set(xscale="log", xlabel="expected degree", ylabel="norm (bin median)",
              title=f"reproducible part (solid) vs theory n_a (dashed); total (dotted)\nD1 {ok['D1']}, D2 {ok['D2']}, D4 outside {frac:.2%}")
    ax[1].set(xscale="log", yscale="log", xlabel="expected degree", ylabel="run-specific norm²", title=f"run-specific part, D3 {ok['D3']}")
    kb = [float(np.exp(np.log(deg[b]).mean())) for b in bins(deg)]
    ax[2].plot(kb, ratio, "o-", color="k", label="data-driven / truth")
    ax[2].axhspan(0.95, 1.05, color="tab:green", alpha=.15)
    ax[2].set(xscale="log", xlabel="expected degree", ylabel="reproducible norm² / planted truth",
              title=f"planted trap: T1 {ok['T1']}, T2 {ok['T2']}, T3 {ok['T3']} (outside {pfrac:.1%} vs 8.3%)")
    for x in ax:
        x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "split_check.png", dpi=125)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
