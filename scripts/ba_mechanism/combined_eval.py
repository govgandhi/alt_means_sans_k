"""Evaluate the uniform rule (logistic growth toward the curvature-weighted fixed point) on the fresh test (seeds 10-12).

Runs: exploration seed 0 (alpha .025, .0125; W10 E5) and test seeds 1-4 (alpha .012, E6, W15).
Per degree bin: pred/toy of medians; 95% bootstrap CI over nodes (test: resampling nodes within seeds,
pooled). Bins whose toy-median CI spans > 2x are excluded. Pass: Spearman >= 0.8 per run and every
non-excluded bin's pred/toy in [1/1.5, 1.5].
Output: results/ba_mechanism/weighted_eval.{png,json}
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[2] / "results/ba_mechanism"
GROUPS = {"FRESH TEST α=.014 E4 W20 (s10-12)": [(f"cpred_s{s}_a0.014_E4_W20", f"toy_n2000_W20_E4_a0.014_d100_s{s}") for s in (10, 11, 12)]}
OLD_GROUPS = {
    "explore α=.025 (s0)": [("wpred_s0_a0.025_E5_W10", "toy_n2000_W10_E5_a0.025_d100_s0")],
    "explore α=.0125 (s0)": [("wpred_s0_a0.0125_E5_W10", "toy_n2000_W10_E5_a0.0125_d100_s0")],
    "TEST α=.012 E6 W15 (s1-4)": [(f"wpred_s{s}_a0.012_E6_W15", f"toy_n2000_W15_E6_a0.012_d100_s{s}") for s in (1, 2, 3, 4)],
}
RNG = np.random.default_rng(0)


def main() -> None:
    out, fig = {}, plt.figure(figsize=(7, 5))
    for j, (name, pairs) in enumerate(GROUPS.items()):
        runs = [(np.load(R / f"{p}.npz"), np.load(R / "toy" / f"{t}.npz")) for p, t in pairs]
        rhos = [float(spearmanr(p["o2_pred"], t["o2_sv"][-1])[0]) for p, t in runs]
        deg = np.concatenate([p["degree"] for p, _ in runs])
        pred = np.concatenate([p["o2_pred"] for p, _ in runs])
        toy = np.concatenate([t["o2_sv"][-1] for _, t in runs])
        e = np.unique(np.round(np.logspace(np.log10(5), np.log10(deg.max()), 15)))
        rows = []
        for lo, hi in zip(e[:-1], e[1:]):
            b = np.flatnonzero((deg >= lo) & (deg < hi))
            if len(b) < 10:
                continue
            boot = [RNG.choice(b, len(b)) for _ in range(500)]
            tm = np.array([np.median(toy[i]) for i in boot])
            ratio = np.array([np.median(pred[i]) / np.median(toy[i]) for i in boot])
            lo_t, hi_t = np.percentile(tm, [2.5, 97.5])
            rows.append({"k": float(np.exp(np.log(deg[b]).mean())), "n": int(len(b)),
                         "ratio": float(np.median(pred[b]) / np.median(toy[b])),
                         "ratio_ci": np.percentile(ratio, [2.5, 97.5]).tolist(),
                         "excluded": bool(hi_t / lo_t > 2)})
        scored = [r for r in rows if not r["excluded"]]
        ok = all(x >= 0.8 for x in rhos) and all(1 / 1.5 <= r["ratio"] <= 1.5 for r in scored)
        out[name] = {"spearman_per_run": rhos, "bins": rows, "pass": bool(ok)}
        ax = fig.add_subplot(1, 1, j + 1)
        for r in rows:
            ax.errorbar(r["k"], r["ratio"], yerr=[[r["ratio"] - r["ratio_ci"][0]], [r["ratio_ci"][1] - r["ratio"]]],
                        fmt="o", color="0.6" if r["excluded"] else "tab:blue", capsize=2)
        ax.axhspan(1 / 1.5, 1.5, color="tab:green", alpha=0.12)
        ax.axhline(1, color="k", ls=":")
        ax.set(xscale="log", yscale="log", xlabel="degree", ylabel="pred / toy (median, 95% CI)",
               title=f"{name}: {'PASS' if ok else 'FAIL'}\nSpearman {', '.join(f'{x:.2f}' for x in rhos)}")
    fig.tight_layout()
    fig.savefig(R / "combined_eval.png", dpi=120)
    (R / "combined_eval.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, "PASS" if v["pass"] else "FAIL", "spearman", [round(x, 3) for x in v["spearman_per_run"]])
        print("   ", [(round(r["k"], 1), round(r["ratio"], 2), "x" if r["excluded"] else "") for r in v["bins"]])


if __name__ == "__main__":
    main()
