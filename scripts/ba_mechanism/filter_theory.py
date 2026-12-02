"""Test the derived logistic filter f_k = 1/(1 + (4 t_k/g_k) e^{-2 s_k tau}) (no fitted constants).

Uses spectral_filter_<tag>.npz (measured c_k, s_k, t_k, tau) and the toy's U0. Rule A: filter
agreement on modes k <= 400 where predicted f in [0.05, 0.95]. Rule B: node flat norms
o_i^2 = sum_k |f_k t_k| P_ik^2 vs the toy's final ||U_bal[i, 1:]||^2.
Output: results/ba_mechanism/filter_theory.{png,json}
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
from spectral_filter import TAGS, corpus_modes  # noqa: E402
from toy_sgns import OUT  # noqa: E402


def main() -> None:
    out, fig = {}, plt.figure(figsize=(16, 5))
    for j, (alpha, tag) in enumerate(TAGS.items()):
        m = np.load(OUT.parent / f"spectral_filter_{tag}.npz")
        vec, run = np.load(OUT / f"{tag}_vectors.npz"), np.load(OUT / f"{tag}.npz")
        P, S, Qt, t, deg = corpus_modes(vec["opt"])
        g = ((P.T @ vec["U0"].astype(np.float64)) ** 2).sum(1)
        x = np.outer(m["tau"], S)
        fp = 1 / (1 + (4 * np.abs(t) / g)[None, :] * np.exp(-2 * x))
        fm = m["c"] / t[None, :]
        sel = (fp[:, :400] >= 0.05) & (fp[:, :400] <= 0.95) & (fm[:, :400] > 0)
        dev = np.abs(np.log(fm[:, :400][sel] / fp[:, :400][sel]))
        okA = bool(np.median(dev) <= 0.3)
        o2p = (np.abs(fp[-1] * t)[None, :] * P**2).sum(1)
        o2t = run["o2_sv"][-1]
        rho, ratio = float(spearmanr(o2p, o2t)[0]), float(np.median(o2t / o2p))
        okB = rho >= 0.8 and 0.67 <= ratio <= 1.5
        out[str(alpha)] = {"A_median_abs_log_dev": float(np.median(dev)), "A_points": int(sel.sum()), "A_pass": okA,
                           "B_spearman": rho, "B_median_toy_over_pred": ratio, "B_pass": bool(okB)}
        ax = fig.add_subplot(1, 3, 1 + j)
        ax.scatter(fp[:, :400][sel], fm[:, :400][sel], s=2, alpha=0.3)
        ax.plot([0.01, 1], [0.01, 1], "k:")
        ax.set(xscale="log", yscale="log", xlabel="predicted f_k (logistic, no fit)", ylabel="measured f_k",
               title=f"α={alpha}: A {'PASS' if okA else 'FAIL'} (median |ln| {np.median(dev):.2f})")
        ax3 = fig.add_subplot(1, 3, 3) if j == 0 else ax3
        e = np.unique(np.round(np.logspace(np.log10(5), np.log10(deg.max()), 15)))
        B = [(deg >= a) & (deg < b) for a, b in zip(e[:-1], e[1:])]
        B = [b for b in B if b.sum() >= 15]
        kc = [np.exp(np.log(deg[b]).mean()) for b in B]
        col = "tab:blue" if alpha == 0.025 else "tab:red"
        ax3.plot(kc, [np.median(o2t[b]) for b in B], "o-", color=col, label=f"toy α={alpha}")
        ax3.plot(kc, [np.median(o2p[b]) for b in B], "s--", color=col, label=f"theory α={alpha} (ρ={rho:.2f}, ratio {ratio:.2f})")
    ax3.set(xscale="log", yscale="log", xlabel="degree", ylabel="final o² (median per bin)", title="B: node flat norms, theory vs toy")
    ax3.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT.parent / "filter_theory.png", dpi=125)
    (OUT.parent / "filter_theory.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
