"""Core-periphery precheck: does a probe's specificity fall as its edges touch more communities?

Graph (seeded): C communities, each core a clique of NC nodes; no core-core edges. Probes are the
only periphery: degree K_P each, PER probes per (community, m), m in M_LIST = communities touched
(home plus m - 1 others drawn at random), K_P / m edges to distinct random nodes of each touched core,
so every touched community gets the same share. Probes are the only links between communities.
Variant CP_VARIANT=balanced: NC = 24; each (m, copy) draws its m - 1 community offsets once and every
community uses them cyclically, and probe edges fill each core round-robin, so every core node gets
exactly 2 probe edges (all core degrees equal) and every community the same load.
Variant CP_VARIANT=four: 4 cores, each a clique of 150; every core node has one extra edge to a node of
another core (every pair of cores joined by an equal random matching), so cores connect on their own. 120 probes of degree 4, 10 per
(home core, m), m in (1, 2, 4); each probe draws its m - 1 other cores at random and lands every edge on a
core node no other probe touches (4 / m edges per touched core).
Variant CP_VARIANT=disjoint: the balanced construction with NC = 48, so every core node gets exactly one
probe edge: no two probes share a core node, and every core node has degree 48.

Specificity KL_i = sum_j p_i(j) log(p_i(j) / q_j), p_i = J_i / M_i, with J from target.expected_counts
(exact, including Gensim's subsampling) at Gensim defaults (W = 5, shrinking window, exponent 0.75,
sample 1e-3, min_count 5), 10 walks of 80 tokens per node, uniform starts; q, kappa from Gensim's tables.

Gate (written before running): the median KL over probes falls strictly with m, and the gap between
m = 1 and m = max exceeds the larger of those two groups' interquartile ranges.

Run:  [CP_VARIANT=balanced] .venv/bin/python scripts/core_periphery/precheck.py
Out:  results/core_periphery/[balanced/]precheck.json, precheck.npz, precheck.png; target.npz (J, N) and graph.npz for
      optimum.py and train.py
"""

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/sampled_target"))
from blog import NEG, L, R, gensim_model  # noqa: E402
from target import expected_counts, gensim_tables  # noqa: E402

VARIANT = os.environ.get("CP_VARIANT", "")
C, NC, K_P, PER, W = 20, {"balanced": 24, "disjoint": 48}.get(VARIANT, 20), 6, 2, 5
M_LIST = (1, 2, 3, 6)
if VARIANT == "four":
    C, NC, K_P, PER, M_LIST = 4, 150, 4, 10, (1, 2, 4)
SEED = 20261209
OUT = ROOT / "results/core_periphery" / VARIANT


def build():
    rng = np.random.default_rng(SEED)
    edges = [(k * NC + a, k * NC + b) for k in range(C) for a in range(NC) for b in range(a + 1, NC)]
    home, m_of = [], []
    v = C * NC
    for k in range(C):
        for m in M_LIST:
            for _ in range(PER):
                comms = np.r_[k, rng.choice(np.delete(np.arange(C), k), m - 1, replace=False)]
                edges += [(int(c * NC + u), v) for c in comms for u in rng.choice(NC, K_P // m, replace=False)]
                home.append(k)
                m_of.append(m)
                v += 1
    i, j = np.array(edges).T
    A = sp.csr_array((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(v, v))
    comm = np.r_[np.repeat(np.arange(C), NC), home]
    return A, comm, np.arange(C * NC, v), np.array(m_of)


def build_balanced():
    rng = np.random.default_rng(SEED)
    edges = [(k * NC + a, k * NC + b) for k in range(C) for a in range(NC) for b in range(a + 1, NC)]
    offsets = {(m, r): np.r_[0, rng.choice(np.arange(1, C), m - 1, replace=False)] for m in M_LIST for r in range(PER)}
    cursor = np.zeros(C, dtype=int)
    home, m_of = [], []
    v = C * NC
    for k in range(C):
        for m in M_LIST:
            for r in range(PER):
                for c in (k + offsets[m, r]) % C:
                    edges += [(int(c * NC + (cursor[c] + u) % NC), v) for u in range(K_P // m)]
                    cursor[c] += K_P // m
                home.append(k)
                m_of.append(m)
                v += 1
    i, j = np.array(edges).T
    A = sp.csr_array((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(v, v))
    comm = np.r_[np.repeat(np.arange(C), NC), home]
    return A, comm, np.arange(C * NC, v), np.array(m_of)


def build_four():
    rng = np.random.default_rng(SEED)
    edges = [(k * NC + a, k * NC + b) for k in range(C) for a in range(NC) for b in range(a + 1, NC)]
    # one inter-core edge per core node: each core splits its nodes evenly over the other cores, and every
    # pair of cores is joined by a random matching of NC / (C - 1) node pairs
    share = [np.array_split(rng.permutation(NC), C - 1) for _ in range(C)]
    for a in range(C):
        for b in range(a + 1, C):
            ua, ub = share[a][b - 1], share[b][a]
            edges += [(int(a * NC + x), int(b * NC + y)) for x, y in zip(ua, rng.permutation(ub))]
    free = [list(rng.permutation(NC)) for _ in range(C)]
    home, m_of = [], []
    v = C * NC
    for k in range(C):
        for m in M_LIST:
            for _ in range(PER):
                for c in np.r_[k, rng.choice(np.delete(np.arange(C), k), m - 1, replace=False)]:
                    edges += [(int(c * NC + free[c].pop()), v) for _ in range(K_P // m)]
                home.append(k)
                m_of.append(m)
                v += 1
    i, j = np.array(edges).T
    A = sp.csr_array((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(v, v))
    comm = np.r_[np.repeat(np.arange(C), NC), home]
    return A, comm, np.arange(C * NC, v), np.array(m_of)


def main() -> None:
    A, comm, probes, m_of = build_four() if VARIANT == "four" else build_balanced() if VARIANT in ("balanced", "disjoint") else build()
    assert connected_components(A)[0] == 1 and A.max() == 1
    deg = A.sum(1)
    q, kappa = gensim_tables(gensim_model("defaults", 0, A), A.shape[0])
    assert (kappa > 0).all()
    J, Nn = expected_counts(A, q, kappa, R, L, W, NEG, True)
    p = J[probes] / J[probes].sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(p > 0, p * np.log(p / q[None, :]), 0).sum(1)
    home_mass = np.array([p[a, comm == comm[i]].sum() for a, i in enumerate(probes)])
    nbr = np.array([np.log(deg[A.indices[A.indptr[i]:A.indptr[i + 1]]]).mean() for i in probes])
    groups = []
    for m in M_LIST:
        s = m_of == m
        q1, med, q3 = np.percentile(kl[s], [25, 50, 75])
        groups.append(dict(m=m, n=int(s.sum()), kl_median=med, kl_iqr=q3 - q1, kl_min=kl[s].min(), kl_max=kl[s].max(),
                           home_mass_median=float(np.median(home_mass[s])), mean_log_nbr_degree=float(nbr[s].mean())))
    meds = [g["kl_median"] for g in groups]
    gap, iqr = meds[0] - meds[-1], max(groups[0]["kl_iqr"], groups[-1]["kl_iqr"])
    res = dict(n=A.shape[0], probes=len(probes), core_degree_range=[float(deg[:C * NC].min()), float(deg[:C * NC].max())],
               subsampled_nodes=int((kappa < 1).sum()), groups=groups, gap=gap, iqr=iqr,
               monotone=bool(np.all(np.diff(meds) < 0)), passed=bool(np.all(np.diff(meds) < 0) and gap > iqr))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "precheck.npz", probes=probes, m=m_of, kl=kl, home_mass=home_mass, nbr=nbr, q=q, kappa=kappa, degree=deg)
    np.savez(OUT / "target.npz", J=J, N=Nn, m=m_of, probes=probes, comm=comm)
    sp.save_npz(OUT / "graph.npz", A)
    (OUT / "precheck.json").write_text(json.dumps(res, indent=1))

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, y, lab in zip(ax, (kl, home_mass, np.exp(nbr)),
                         ("specificity KL(p_i || q)", "share of contexts in home community", "geo. mean neighbour degree")):
        for x, m in enumerate(M_LIST):
            s = m_of == m
            a.scatter(x + rng.uniform(-0.15, 0.15, s.sum()), y[s], s=10, alpha=0.6, color="C0")
            a.hlines(np.median(y[s]), x - 0.3, x + 0.3, color="k")
        a.set_xticks(range(len(M_LIST)), [str(m) for m in M_LIST])
        a.set_xlabel("communities touched, m")
        a.set_ylabel(lab)
    ax[0].set_title(f"gate {'PASS' if res['passed'] else 'FAIL'}", fontsize=10)
    fig.suptitle(f"{C} clique cores of {NC}, {len(probes)} probes of degree {K_P}, W={W}, Gensim defaults", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "precheck.png", dpi=150)

    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, indent=1))
    print("  m   n  KL_med  KL_IQR  KL_min  KL_max  home_mass  <log k_nbr>")
    for g in groups:
        print(f"{g['m']:3d} {g['n']:3d}  {g['kl_median']:6.3f}  {g['kl_iqr']:6.3f}  {g['kl_min']:6.3f}  {g['kl_max']:6.3f}"
              f"  {g['home_mass_median']:9.3f}  {g['mean_log_nbr_degree']:6.3f}")


if __name__ == "__main__":
    main()
