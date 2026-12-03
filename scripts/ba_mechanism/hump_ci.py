"""Plateau + hump view with seed-level CIs (analysis/ba_turnover_theory.md, "Plateau + hump").

Absolute balanced norm vs degree (panel A) and vs k/N (panel B) for N = 10^4, 3x10^4, 10^5,
5 seeds each. Bins of 1/8 decade, merged left to right until >= 20 nodes per seed. Point =
mean of per-seed bin means; bars = seed-level 95% CI (t, 4 dof); marker area ~ nodes per bin.
Evaluates C1/C2 as written. Output: results/ba_mechanism/hump_ci.{png,json}
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import t as tdist

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T = tdist.ppf(0.975, 4)
COLORS = {10_000: "tab:blue", 30_000: "tab:green", 100_000: "tab:orange"}


def seeds(N):
    paths = ([ROOT / f"results/step0/runs/ba_A_s{s}.npz" for s in range(5)] if N == 10_000 else
             [ROOT / f"results/ba_mechanism/runs/ba_N{N}_W10_E5_s{s}.npz" for s in range(5)])
    return [(np.load(p)["x" if N == 10_000 else "degree"], np.load(p)["balanced_norm"]) for p in paths]


def merged_bins(runs):
    lo = np.log10(5)
    fine = np.arange(lo, max(np.log10(d.max()) for d, _ in runs) + 0.125, 0.125)
    edges, start = [fine[0]], 0
    for i in range(1, len(fine)):
        counts = [((np.log10(d) >= edges[-1]) & (np.log10(d) < fine[i])).sum() for d, _ in runs]
        if min(counts) >= 20:
            edges.append(fine[i])
    edges[-1] = fine[-1] + 1e-9  # leftover sparse tail merged into the last bin
    return np.array(edges)


def analyse(N):
    runs = seeds(N)
    e = merged_bins(runs)
    per_seed = np.array([[y[(np.log10(d) >= a) & (np.log10(d) < b)].mean() for a, b in zip(e[:-1], e[1:])] for d, y in runs])
    nodes = np.array([min(((np.log10(d) >= a) & (np.log10(d) < b)).sum() for d, _ in runs) for a, b in zip(e[:-1], e[1:])])
    kc = np.array([np.exp(np.mean(np.concatenate([np.log(d[(np.log10(d) >= a) & (np.log10(d) < b)]) for d, _ in runs])))
                   for a, b in zip(e[:-1], e[1:])])
    plateau = np.array([y[(d >= 20) & (d <= 30)].mean() for d, y in runs])
    cand = np.flatnonzero(kc >= 40)
    h = cand[np.argmax(per_seed.mean(0)[cand])]
    D = per_seed[:, h] - plateau
    ci = T * D.std(ddof=1) / np.sqrt(5)
    return dict(k=kc, mean=per_seed.mean(0), ci=T * per_seed.std(0, ddof=1) / np.sqrt(5), nodes=nodes,
                plateau=float(plateau.mean()), hump_bin=int(h), hump_k=float(kc[h]), hump_kN=float(kc[h] / N),
                D=float(D.mean()), D_ci=float(ci), D_lower=float(D.mean() - ci))


def main() -> None:
    res = {N: analyse(N) for N in COLORS}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, use_kN in zip(axes, (False, True)):
        for N, r in res.items():
            x = r["k"] / N if use_kN else r["k"]
            c = COLORS[N]
            ax.errorbar(x, r["mean"], r["ci"], color=c, lw=1, capsize=2, fmt="none")
            ax.scatter(x, r["mean"], s=8 + 6 * np.log10(r["nodes"]) ** 2, color=c,
                       label=f"N = {N:,}: plateau {r['plateau']:.3f}, hump D = {r['D']:+.3f} ± {r['D_ci']:.3f}")
            ax.axhline(r["plateau"], color=c, ls="--", lw=1)
            hx = x[r["hump_bin"]]
            ax.axvspan(hx / 10**0.0625, hx * 10**0.0625, color=c, alpha=0.12)
        ax.set(xscale="log", xlabel="k / N" if use_kN else "degree k")
        ax.legend(fontsize=8, loc="lower center")
    axes[0].set(ylabel="absolute balanced norm", title="A: vs degree (dashed: plateau, degrees 20–30)")
    axes[1].set(title="B: vs k/N (shaded: hump bin); bars = seed-level 95% CI; size ~ nodes per bin")
    c1 = res[10_000]["D_lower"] > 0 and res[100_000]["D_lower"] > 0
    dkN = abs(np.log10(res[10_000]["hump_kN"]) - np.log10(res[100_000]["hump_kN"]))
    dk = abs(np.log10(res[10_000]["hump_k"]) - np.log10(res[100_000]["hump_k"]))
    c2 = dkN <= 0.2 and dkN < dk
    fig.suptitle(f"Plateau + hump (post hoc): C1 real {'PASS' if c1 else 'FAIL'}; "
                 f"C2 k/N-aligned {'PASS' if c2 else 'FAIL'} (Δlog k/N = {dkN:.2f}, Δlog k = {dk:.2f} decades)")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/hump_ci.png", dpi=130)
    out = {str(N): {k: v for k, v in r.items() if k not in ("k", "mean", "ci", "nodes")} |
           {"bins": [{"k": float(a), "mean": float(b), "ci": float(c), "min_nodes_per_seed": int(n)}
                     for a, b, c, n in zip(r["k"], r["mean"], r["ci"], r["nodes"])]} for N, r in res.items()}
    out |= {"C1_pass": bool(c1), "C2_pass": bool(c2), "dlog_kN": float(dkN), "dlog_k": float(dk)}
    (ROOT / "results/ba_mechanism/hump_ci.json").write_text(json.dumps(out, indent=1))
    for N, r in res.items():
        print(f"N={N}: plateau {r['plateau']:.3f}; hump at k={r['hump_k']:.0f} (k/N {r['hump_kN']:.4f}); "
              f"D={r['D']:+.3f} ± {r['D_ci']:.3f} (lower {r['D_lower']:+.3f}); bins {len(r['k'])}, "
              f"min nodes/seed in last bin {r['nodes'][-1]}")
    print(f"C1 {c1}; C2 {c2}: dlog k/N {dkN:.2f}, dlog k {dk:.2f}")


if __name__ == "__main__":
    main()
