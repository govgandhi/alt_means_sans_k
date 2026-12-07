"""R3a: per-row relaxation law for the flat part (analysis/ba_turnover_theory.md, "R3a").

Law (once the d-1 free dimensions are filled, tau > tau*): row i relaxes toward its fully memorized
level S_i (weighted rank-99 fit of the corpus noise, no training) at a rate r_i * kappa(tau), with
r_i = M_i its positive weight and kappa a single field shared by all rows:
    o_i^2(tau) = S_i * (1 - exp(-r_i * Lambda(tau)))^2,   Lambda(tau) = int_{tau*}^{tau} kappa.
Test of the node-level form: at each snapshot one global Lambda is chosen (least squares in log o^2
over all nodes); the law must then reproduce the per-degree-bin medians (ratio within [0.8, 1.25])
and the peak bin. The global Lambda(tau) is reported for R3b, which must derive it.
Usage: .venv-toy/bin/python -I scripts/ba_mechanism/relax_law.py TAG [TAG ...]
Output: results/ba_mechanism/relax_law_<TAG>.json, relax_law.png
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_sgns import K, OUT, counts, degrees, optimum_scores, walks  # noqa: E402

RANK = 99
EDGES = [5, 7, 10, 14, 20, 28, 40, 400]


def memorized_level(n, W, seed):
    deg = degrees(n, seed)
    C, tok = counts(walks(deg, W, np.random.default_rng(9000 + seed)), n)
    a = optimum_scores(tok, collision=False)
    q = tok**0.75 / (tok**0.75).sum()
    M = C.sum(1)
    A = C * expit(-a)[None, :] - K * np.outer(M, q * expit(a))
    r, c = M, K * q * expit(a)
    P, s, Qt = np.linalg.svd(A / np.sqrt(r)[:, None] / np.sqrt(c)[None, :])
    L, Rt = P[:, :RANK] / np.sqrt(r)[:, None], Qt[:RANK].T / np.sqrt(c)[:, None]
    ql, rl = np.linalg.qr(L)
    qr_, rr = np.linalg.qr(Rt)
    b, sv, _ = np.linalg.svd(rl @ np.diag(s[:RANK]) @ rr.T)
    return deg, r, ((ql @ b * np.sqrt(sv)) ** 2).sum(1)


def law(S, r, lam):
    return S * (1 - np.exp(-r * lam)) ** 2


def main() -> None:
    fig, axes = plt.subplots(1, len(sys.argv) - 1, figsize=(7 * (len(sys.argv) - 1), 5), squeeze=False)
    for ax, tag in zip(axes[0], sys.argv[1:]):
        run = np.load(OUT / f"{tag}.npz")
        n, W, E = len(run["degree"]), int(tag.split("_W")[1].split("_")[0]), int(tag.split("_E")[1].split("_")[0])
        alpha = float(tag.split("_a")[1].split("_")[0])
        deg, r, S = memorized_level(n, W, int(tag.split("_s")[1].split("_")[0]))
        f = run["epochs"] / E
        taus = E * (alpha * f - (alpha - 1e-4) * f**2 / 2)
        bins = [(lo, hi) for lo, hi in zip(EDGES[:-1], EDGES[1:]) if ((deg >= lo) & (deg < hi)).sum() >= 10]
        rows = []
        for t, o2 in zip(taus, run["o2_sv"]):
            res = minimize_scalar(lambda x: np.mean((np.log(law(S, r, np.exp(x))) - np.log(o2)) ** 2), bounds=(-20, 5), method="bounded")
            lam = float(np.exp(res.x))
            pred = law(S, r, lam)
            med_o = [float(np.median(o2[(deg >= lo) & (deg < hi)])) for lo, hi in bins]
            med_p = [float(np.median(pred[(deg >= lo) & (deg < hi)])) for lo, hi in bins]
            rows.append({"tau": float(t), "Lambda": lam, "rms_log": float(np.sqrt(res.fun)), "obs": med_o, "pred": med_p,
                         "ratio": [p / o for p, o in zip(med_p, med_o)],
                         "peak_obs": int(np.argmax(med_o)), "peak_pred": int(np.argmax(med_p))})
        late = [x for x in rows if x["tau"] > 0.06]
        ok = bool(late) and all(0.8 <= q <= 1.25 for x in late for q in x["ratio"]) and all(abs(x["peak_obs"] - x["peak_pred"]) <= 1 for x in late)
        out = {"tag": tag, "bins": bins, "S_bin_median": [float(np.median(S[(deg >= lo) & (deg < hi)])) for lo, hi in bins],
               "snapshots": rows, "pass_late": ok}
        (OUT.parent / f"relax_law_{tag}.json").write_text(json.dumps(out, indent=1))
        print(tag, "S medians", [round(v, 3) for v in out["S_bin_median"]], "pass (tau > 0.06):", ok)
        for x in rows[:: max(1, len(rows) // 12)]:
            print(f"  tau {x['tau']:.3f} Lambda {x['Lambda']:.2e} rms {x['rms_log']:.2f} peak obs/pred {x['peak_obs']}/{x['peak_pred']} "
                  f"ratio {' '.join(f'{q:.2f}' for q in x['ratio'])}")
        ks = [np.sqrt(lo * hi) for lo, hi in bins]
        for x in rows[:: max(1, len(rows) // 6)]:
            ax.plot(ks, x["obs"], "o-", color=plt.cm.viridis(x["tau"] / taus.max()))
            ax.plot(ks, x["pred"], "--", color=plt.cm.viridis(x["tau"] / taus.max()))
        ax.set(xscale="log", yscale="log", xlabel="degree", ylabel="median o² (solid: run, dashed: law)",
               title=f"{tag}\nlaw with one global Λ(τ) per snapshot; late pass {ok}")
    fig.tight_layout()
    fig.savefig(OUT.parent / "relax_law.png", dpi=120)


if __name__ == "__main__":
    main()
