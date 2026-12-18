"""Core-periphery figure: specificity and optimal norm against communities touched, degree and specificity.

Input:  results/core_periphery/precheck.npz (KL, degree), target.npz (probes, m), opt_d100_s0.npz.
Panels: (a) KL vs m, (b) optimal norm vs m, (c) optimal norm vs degree (all nodes; cores grey),
        (d) optimal norm vs KL. Spearman rank correlation per m in the legends of (c) and (d); in (c)
        it is undefined for probes (all degree 6) and given for cores.
Run:   .venv/bin/python scripts/core_periphery/figure.py
Out:   results/core_periphery/norms.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parents[2] / "results/core_periphery"


def main() -> None:
    pc, z = np.load(OUT / "precheck.npz"), np.load(OUT / "target.npz")
    kl, deg, m_of, probes = pc["kl"], pc["degree"], z["m"], z["probes"]
    opt = np.linalg.norm(np.load(OUT / "opt_d100_s0.npz")["U"], axis=1)
    cores = np.arange(probes.min())
    M_LIST = sorted(set(m_of.tolist()))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a, y, lab in zip(ax[:2], (kl, opt[probes]), ("(a) specificity KL(p_i || q)", "(b) optimal norm (exact loss, d=100)")):
        for x, mm in enumerate(M_LIST):
            s = m_of == mm
            a.scatter(x + rng.uniform(-0.15, 0.15, s.sum()), y[s], s=10, alpha=0.6, color=f"C{x}")
            a.hlines(np.median(y[s]), x - 0.3, x + 0.3, color="k")
        a.set_xticks(range(len(M_LIST)), [str(mm) for mm in M_LIST])
        a.set_xlabel("communities touched, m")
        a.set_ylabel(lab)
    rho_c = spearmanr(deg[cores], opt[cores]).statistic
    ax[2].scatter(deg[cores] + rng.uniform(-0.2, 0.2, len(cores)), opt[cores], s=10, alpha=0.5, color="0.5",
                  label=f"cores  ρ={rho_c:.2f}")
    for x, mm in enumerate(M_LIST):
        s = m_of == mm
        ax[2].scatter(deg[probes[s]] + rng.uniform(-0.2, 0.2, s.sum()), opt[probes[s]], s=10, alpha=0.6, color=f"C{x}",
                      label=f"m={mm}  ρ undefined (all degree 6)")
        rho = spearmanr(kl[s], opt[probes[s]]).statistic
        ax[3].scatter(kl[s], opt[probes[s]], s=10, color=f"C{x}", label=f"m={mm}  ρ={rho:.2f}")
    ax[2].set_xlabel("degree (jittered)")
    ax[2].set_ylabel("(c) optimal norm")
    ax[3].set_xlabel("specificity KL(p_i || q)")
    ax[3].set_ylabel("(d) optimal norm")
    for a in ax[2:]:
        a.legend(fontsize=7)
    fig.suptitle("160 probes of degree 6 on 20 clique cores of 20; W=5, Gensim defaults; balanced gauge; ρ = Spearman", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "norms.png", dpi=150)
    print(f"cores rho(deg, norm) {rho_c:.3f}; per-m rho(KL, norm):",
          {mm: round(float(spearmanr(kl[m_of == mm], opt[probes[m_of == mm]]).statistic), 3) for mm in M_LIST})


if __name__ == "__main__":
    main()
