"""Stage 1, Step 1, revised estimator (analysis/structure_noise_split.md): Gram-domain split check.

Same inputs as split_check.py. Cross-run Gram G = sum_{m != m'} X_m X_m'^T / (M(M-1)), compared with
the theory's X* X*^T without any square root (unbiased). Rules G1-G4 on the real runs; T2', T3' on a
planted trap (1.1x theory + reproducible signal outside the theory row space carrying 10% of the
planted theory Gram + each run's real trained remainder).
Output: results/split/split_check_gram.{json,png}
Run: .venv/bin/python -I scripts/split/split_check_gram.py
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_check import OUT, K, SEEDS, balanced, bins  # noqa: E402


def cross(runs, Zt):
    M = len(runs)
    Uc = np.hstack([u for u, _ in runs])
    d = runs[0][0].shape[1]
    B = np.zeros((M * d, M * d))
    for i, (_, vi) in enumerate(runs):
        for j, (_, vj) in enumerate(runs):
            if i != j:
                B[i * d:(i + 1) * d, j * d:(j + 1) * d] = vi.T @ vj
    B /= M * (M - 1)
    diag = ((Uc @ B) * Uc).sum(1)
    ZU = Zt.T @ Uc
    return dict(diag=diag, inside=float(np.trace(ZU @ B @ ZU.T)), blockgram=ZU @ B @ ZU.T,
                own=np.mean([((u @ (v.T @ v)) * u).sum(1) for u, v in runs], axis=0))


def main() -> None:
    t = np.load(OUT / "dcsbm_theory.npz")
    g, R, q, n_a, deg = t["g"], t["R"], t["q"], t["n_a"], t["degree"]
    N = len(g)
    n = np.bincount(g, minlength=K).astype(float)
    Zt = np.zeros((N, K))
    Zt[np.arange(N), g] = 1 / np.sqrt(n[g])
    Us, S, Vst = np.linalg.svd(np.sqrt(n)[:, None] * R, full_matrices=False)
    Uth, Vth = (Zt @ Us) * np.sqrt(S), Vst.T * np.sqrt(S)
    th = cross([(Uth, Vth), (Uth, Vth)], Zt)
    xstar2, th_trace = th["diag"], th["diag"].sum()
    th_cos = th["blockgram"] / np.sqrt(np.outer(np.diag(th["blockgram"]), np.diag(th["blockgram"])))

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

    real = cross(runs, Zt)
    ratio_real = real["diag"] / xstar2
    res, ok = {}, {"G1": True, "G4": True}
    for a in range(K):
        sel = g == a
        bb = bins(deg[sel])
        med = np.array([np.median(ratio_real[sel][b]) for b in bb])
        g1 = bool(np.all(np.abs(med - 1) <= 0.04) and med.max() - med.min() <= 0.04)
        rho = float(spearmanr((real["own"] - real["diag"])[sel], deg[sel])[0])
        ok["G1"] &= g1
        ok["G4"] &= rho > 0.5
        res[f"block{a}"] = {"k": [float(np.exp(np.log(deg[sel][b]).mean())) for b in bb], "G_over_theory": med.tolist(),
                            "G1": g1, "spearman_run_specific_deg": rho}
    frac = (real["diag"].sum() - real["inside"]) / th_trace
    ok["G2"] = bool(frac <= 0.02)
    bg = real["blockgram"]
    cos = bg / np.sqrt(np.outer(np.diag(bg), np.diag(bg)))
    ok["G3"] = bool(np.all(np.abs(cos - th_cos) <= 0.01))
    res |= {"outside_frac": float(frac), "cos": cos.tolist(), "theory_cos": th_cos.tolist()}

    prng = np.random.default_rng(1)
    E0 = prng.standard_normal((N, 3))
    E0 /= np.linalg.norm(E0, axis=1, keepdims=True)
    E0 *= (np.log(deg) - np.log(deg).min() + 0.5)[:, None]
    for a in range(K):
        E0[g == a] -= E0[g == a].mean(0)
    F0 = prng.standard_normal((N, 3))
    F0 -= Vth @ np.linalg.lstsq(Vth, F0, rcond=None)[0]
    E, F = balanced(E0, F0)
    egram = ((E @ (F.T @ F)) * E).sum(1)
    c = (0.1 * 1.21**2 * th_trace / egram.sum()) ** 0.25
    E, F = E * c, F * c
    truth = 1.21**2 * xstar2 + ((E @ (F.T @ F)) * E).sum(1)
    planted = [(np.hstack([1.1 * Uth, E, Ub @ Qf[:, K:]]), np.hstack([1.1 * Vth, F, Vb @ Qf[:, K:]]))
               for (Ub, Vb), Qf in zip(runs, fits)]
    pl = cross(planted, Zt)
    pr = [float(np.median(pl["diag"][b] / truth[b])) for b in bins(deg)]
    pfrac = (pl["diag"].sum() - pl["inside"]) / (1.21**2 * th_trace)
    ok["T2'"] = bool(np.all(np.abs(np.array(pr) - 1) <= 0.05))
    ok["T3'"] = bool(0.08 <= pfrac <= 0.12)
    res["planted"] = {"G_over_truth_by_bin": pr, "outside_frac": float(pfrac), "truth": 0.10}
    res["verdicts"] = ok
    (OUT / "split_check_gram.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    cols = ["tab:blue", "tab:orange", "tab:green"]
    for a in range(K):
        sel = g == a
        bb = bins(deg[sel])
        kk = res[f"block{a}"]["k"]
        ax[0].plot(kk, res[f"block{a}"]["G_over_theory"], "o-", color=cols[a], label=f"block {a}")
        ax[1].plot(kk, [np.median((real["own"] - real["diag"])[sel][b]) for b in bb], "o-", color=cols[a], label=f"block {a}")
    ax[0].axhspan(0.96, 1.04, color="tab:green", alpha=.15, label="G1 band")
    ax[0].set(xscale="log", xlabel="expected degree", ylabel="reproducible score-row norm² / theory",
              title=f"reproducible part (no theory used) vs theory\nG1 {ok['G1']}, G3 {ok['G3']}, outside theory {frac:.2%} (G2 {ok['G2']})")
    ax[1].set(xscale="log", yscale="log", xlabel="expected degree", ylabel="run-specific score-row norm²", title=f"run-specific part, G4 {ok['G4']}")
    kb = [float(np.exp(np.log(deg[b]).mean())) for b in bins(deg)]
    ax[2].plot(kb, pr, "o-", color="k")
    ax[2].axhspan(0.95, 1.05, color="tab:green", alpha=.15)
    ax[2].set(xscale="log", xlabel="expected degree", ylabel="estimate / planted truth",
              title=f"planted trap: T2' {ok[chr(84)+'2' + chr(39)]}, T3' {ok[chr(84)+'3'+chr(39)]} (outside {pfrac:.1%} vs 10%)")
    for x in ax[:2]:
        x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "split_check_gram.png", dpi=125)
    print(json.dumps({k: res[k] for k in ("outside_frac", "verdicts", "planted")}, indent=1))
    for a in range(K):
        print(a, [round(x, 3) for x in res[f"block{a}"]["G_over_theory"]], round(res[f"block{a}"]["spearman_run_specific_deg"], 3))
    print(np.round(cos - th_cos, 4))


if __name__ == "__main__":
    main()
