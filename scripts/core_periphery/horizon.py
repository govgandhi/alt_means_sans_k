"""Context horizon against window size, exact (no training). For each core-periphery construction and
W = 1..10, the expected co-occurrence counts J(W) (target.expected_counts, Gensim defaults: shrinking window,
10 walks of 80 tokens per node, uniform starts, subsampling kappa and negative table q as saved by precheck.py,
which do not depend on W). Per probe: specificity KL(p_i || q); share of core contexts in the home community;
effective number of communities reached, exp(entropy of the probe's core-context mass over communities).
W = 5 is checked against the saved target.npz.

Input:  results/core_periphery/{,balanced,disjoint,four}/graph.npz, target.npz, precheck.npz
Run:    .venv/bin/python scripts/core_periphery/horizon.py
Out:    results/core_periphery/horizon.png, horizon_kl.png (specificity row only), horizon.json
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/sampled_target"))
from blog import NEG, L, R  # noqa: E402
from target import expected_counts  # noqa: E402

OUT = ROOT / "results/core_periphery"
VARIANTS = (("", "(a) random attachment"), ("balanced", "(b) balanced"), ("disjoint", "(c) disjoint"), ("four", "(d) four cores"))
WS = range(1, 11)


def measures(J: np.ndarray, q: np.ndarray, probes: np.ndarray, comm: np.ndarray, m_of: np.ndarray, home: np.ndarray):
    n_core = probes.min()
    p = J[probes] / J[probes].sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(p > 0, p * np.log(p / q), 0).sum(1)
    C = comm[:n_core].max() + 1
    mass = np.stack([p[:, :n_core][:, comm[:n_core] == c].sum(1) for c in range(C)], 1)
    mass /= mass.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        neff = np.exp(-np.where(mass > 0, mass * np.log(mass), 0).sum(1))
    return kl, mass[np.arange(len(probes)), home], neff


def main() -> None:
    res = {}
    fig, ax = plt.subplots(3, 4, figsize=(16, 10), sharex=True)
    for col, (v, title) in enumerate(VARIANTS):
        A = sp.csr_array(sp.load_npz(OUT / v / "graph.npz"))
        t, z = np.load(OUT / v / "target.npz"), np.load(OUT / v / "precheck.npz")
        probes, m_of, comm, q, kappa = t["probes"], t["m"], t["comm"], z["q"], z["kappa"]
        home = comm[probes]
        M = sorted(set(m_of.tolist()))
        out = {m: {"kl": [], "home": [], "neff": []} for m in M}
        for W in WS:
            J, _ = expected_counts(A, q, kappa, R, L, W, NEG, True)
            if W == 5:
                assert np.allclose(J, t["J"]), f"{v}: W=5 does not reproduce target.npz"
            for key, y in zip(("kl", "home", "neff"), measures(J, q, probes, comm, m_of, home)):
                for m in M:
                    out[m][key].append(float(np.median(y[m_of == m])))
        res[v or "random"] = {str(m): out[m] for m in M}
        for r, (key, lab) in enumerate((("kl", "specificity KL(p_i || q)"), ("home", "home-community share\nof core contexts"),
                                        ("neff", "effective no. of communities\nexp(entropy)"))):
            for x, m in enumerate(M):
                ax[r, col].plot(WS, out[m][key], "o-", ms=3, color=f"C{x + 1}", label=f"m={m}")
            ax[r, 0].set_ylabel(lab)
            ax[r, col].axvline(5, color="0.7", lw=0.6)
        ax[0, col].set_title(title, loc="left", fontsize=10)
        ax[0, col].legend(fontsize=7)
        ax[2, col].set_xlabel("window W")
    fig.suptitle("Context horizon vs window, exact expected counts (no training); median over probes per m; "
                 "Gensim defaults, grey line = W=5 used elsewhere", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "horizon.png", dpi=150)
    f1, a1 = plt.subplots(1, 4, figsize=(16, 3.6))
    for col, (v, title) in enumerate(VARIANTS):
        for x, (m, d) in enumerate(res[v or "random"].items()):
            a1[col].plot(WS, d["kl"], "o-", ms=3, color=f"C{x + 1}", label=f"m={m}")
        a1[col].axvline(5, color="0.7", lw=0.6)
        a1[col].set_title(title, loc="left", fontsize=10)
        a1[col].set_xlabel("window W")
        a1[col].set_xticks(list(WS))
        a1[col].legend(fontsize=7)
    a1[0].set_ylabel("specificity KL(p_i || q)\n(median over probes)")
    f1.tight_layout()
    f1.savefig(OUT / "horizon_kl.png", dpi=150)
    (OUT / "horizon.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
