"""Core-periphery precheck: does a periphery node's specificity fall as its edges span more communities?

Graph (seeded): C communities, each a core of NC nodes (Erdos-Renyi, p = P_CORE) plus NP periphery
nodes. A fraction EPS of core-core edges join cores of different communities (random endpoints).
Each periphery node has a cell (k_p, mu): k_p edges, mu of them to one core node in each of mu
distinct other communities, k_p - mu to distinct nodes of its own core (endpoints uniform).
Cells are assigned round-robin, so every cell has the same number of nodes.

Specificity KL_i = sum_j p_i(j) log(p_i(j) / q_j), p_i = J_i / M_i, at Gensim defaults (W = 5,
shrinking window, exponent 0.75, sample 1e-3, min_count 5), 10 walks of 80 tokens per node, uniform
starts. q is read from Gensim's table (target.gensim_tables). Every node here has keep probability 1
(asserted), so target.py's J reduces to
  J_ij = R n sum_{g<=W} rho_g [cum_{L-1-g}(i) (P^g)_ij + cum_{L-1-g}(j) (P^g)_ji],
computed for a sample of periphery rows only (checked against target.expected_counts on a small graph).

Gate (written before running): for each k_p, the median KL falls strictly with mu, and the gap
between mu = 0 and mu = max exceeds the larger of those two cells' interquartile ranges.

Run:  .venv/bin/python scripts/core_periphery/precheck.py            (both EPS, plus the small check)
Out:  results/core_periphery/precheck_eps{EPS}.json, .npz
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/sampled_target"))
from blog import NEG, L, R, gensim_model  # noqa: E402
from target import expected_counts, gensim_tables  # noqa: E402

C, NC, NP, P_CORE, W = 50, 50, 200, 0.3, 5
EPS_LIST = (0.01, 0.05)
CELLS = [(k, mu) for k in (2, 3, 4, 6) for mu in range(k + 1)] + [(10, mu) for mu in (0, 2, 5, 10)]
N_SAMPLE = 100  # periphery rows per cell
SEED = 20261209
OUT = ROOT / "results/core_periphery"


def build(eps: float, c: int, nc: int, npp: int, seed: int):
    rng = np.random.default_rng(seed)
    n = c * (nc + npp)
    comm = np.concatenate([np.repeat(np.arange(c), nc), np.repeat(np.arange(c), npp)])
    edges = set()
    for k in range(c):
        iu = np.triu_indices(nc, 1)
        keep = rng.random(len(iu[0])) < P_CORE
        edges |= {(k * nc + a, k * nc + b) for a, b in zip(iu[0][keep], iu[1][keep])}
    n_out = round(eps * len(edges) / (1 - eps))
    while n_out:
        c1, c2 = rng.choice(c, 2, replace=False)
        e = tuple(sorted((c1 * nc + rng.integers(nc), c2 * nc + rng.integers(nc))))
        if e not in edges:
            edges.add(e)
            n_out -= 1
    cell = np.full(n, -1)
    for b in range(c * npp):
        v, k = c * nc + b, b // npp
        cell[v] = b % len(CELLS)
        kp, mu = CELLS[cell[v]]
        own = k * nc + rng.choice(nc, kp - mu, replace=False)
        others = rng.choice(np.delete(np.arange(c), k), mu, replace=False)
        edges |= {(int(u), v) for u in np.concatenate([own, others * nc + rng.integers(nc, size=mu)])}
    i, j = np.array(sorted(edges)).T
    A = sp.csr_array((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    return A, comm, cell


def rows_J(A: sp.csr_array, S: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    P = sp.csr_array(sp.diags(1 / A.sum(1)) @ A)
    s = [np.full(n, 1 / n)]
    for _ in range(L - 1):
        s.append(P.T @ s[-1])
    cum = np.cumsum(s, axis=0)
    rho = [(W + 1 - g) / W for g in range(1, W + 1)]
    Rg = np.zeros((len(S), n))
    Rg[np.arange(len(S)), S] = 1
    Cg = Rg.T.copy()
    J = np.zeros((len(S), n))
    for g in range(1, W + 1):
        Rg, Cg = (P.T @ Rg.T).T, P @ Cg
        J += rho[g - 1] * (cum[L - 1 - g][S, None] * Rg + cum[L - 1 - g][None, :] * Cg.T)
    return J * R * n


def tables(A: sp.csr_array) -> np.ndarray:
    q, kappa = gensim_tables(gensim_model("defaults", 0, A), A.shape[0])
    assert (kappa == 1).all() and (q > 0).all(), "closed form needs keep probability 1 and no dropped nodes"
    return q


def small_check() -> float:
    A, _, cell = build(0.05, 12, 12, 23, SEED)
    q = np.full(A.shape[0], 1 / A.shape[0])  # J does not depend on q
    S = np.flatnonzero(cell >= 0)[:30]
    J_full, _ = expected_counts(A, q, np.ones(A.shape[0]), R, L, W, NEG, True)
    err = float(np.abs(rows_J(A, S) - J_full[S]).max() / J_full[S].max())
    assert err < 1e-10, err
    return err


def kl_rows(J: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = J / J.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, p * np.log(p / q[None, :]), 0).sum(1)


def run(eps: float) -> dict:
    A, comm, cell = build(eps, C, NC, NP, SEED)
    assert connected_components(A)[0] == 1
    deg = A.sum(1)
    q = tables(A)
    rng = np.random.default_rng([SEED, 1])
    S = np.concatenate([rng.choice(np.flatnonzero(cell == ci), N_SAMPLE, replace=False) for ci in range(len(CELLS))])
    J = rows_J(A, S)
    kl = kl_rows(J, q)
    own = np.array([J[a, comm == comm[i]].sum() / J[a].sum() for a, i in enumerate(S)])
    nbr = np.array([np.log(deg[A.indices[A.indptr[i]:A.indptr[i + 1]]]).mean() for i in S])
    table = []
    for ci, (kp, mu) in enumerate(CELLS):
        m = cell[S] == ci
        q1, med, q3 = np.percentile(kl[m], [25, 50, 75])
        table.append(dict(k_p=kp, mu=mu, n=int(m.sum()), kl_median=med, kl_iqr=q3 - q1,
                          own_community_mass=float(np.median(own[m])), mean_log_nbr_degree=float(nbr[m].mean())))
    gate = {}
    for kp in sorted({k for k, _ in CELLS}):
        rows = [t for t in table if t["k_p"] == kp]
        meds = [t["kl_median"] for t in rows]
        gap = meds[0] - meds[-1]
        gate[kp] = dict(monotone=bool(np.all(np.diff(meds) < 0)), gap=gap,
                        iqr=max(rows[0]["kl_iqr"], rows[-1]["kl_iqr"]),
                        passed=bool(np.all(np.diff(meds) < 0) and gap > max(rows[0]["kl_iqr"], rows[-1]["kl_iqr"])))
    core = np.arange(A.shape[0]) < C * NC
    res = dict(eps=eps, n=A.shape[0], edges=int(A.nnz // 2), core_degree_median=float(np.median(deg[:C * NC])),
               periphery_edges_foreign_fraction=float(sum(mu for _, mu in CELLS) / sum(k for k, _ in CELLS)),
               table=table, gate=gate, passed=all(g["passed"] for g in gate.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"precheck_eps{eps}.npz", S=S, kl=kl, own=own, nbr=nbr, cell=cell[S], q=q, degree=deg, core=core)
    (OUT / f"precheck_eps{eps}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(f"small-graph check vs target.expected_counts: max rel err {small_check():.1e}", flush=True)
    for eps in EPS_LIST:
        r = run(eps)
        print(f"\neps {eps}: n {r['n']}, edges {r['edges']}, median core degree {r['core_degree_median']:.0f}, gate {'PASS' if r['passed'] else 'FAIL'}")
        print(" k_p  mu    n  KL_med  KL_IQR  own_mass  <log k_nbr>")
        for t in r["table"]:
            print(f"{t['k_p']:4d} {t['mu']:3d} {t['n']:4d}  {t['kl_median']:6.3f}  {t['kl_iqr']:6.3f}  {t['own_community_mass']:8.3f}  {t['mean_log_nbr_degree']:6.3f}")
        for kp, g in r["gate"].items():
            print(f"  k_p {kp}: monotone {g['monotone']}, gap {g['gap']:.3f} vs IQR {g['iqr']:.3f} -> {'pass' if g['passed'] else 'FAIL'}")
