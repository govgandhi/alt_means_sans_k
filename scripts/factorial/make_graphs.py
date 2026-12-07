"""Build the factorial graph F and its coupled control C (analysis/evidence_design.md, Section 3).

F: sampled degree-corrected block model, N = 8000: 2 large communities (3000 nodes) and 10 small (200);
   expected degree 4 (low) or 40 (high), assigned independently of community, half the nodes each;
   80% of each node's expected edges inside its community. Edges are independent Bernoulli draws:
   inside community c, p_ij = (0.8 k_i)(0.8 k_j) / sum_{l in c} 0.8 k_l; across the whole graph,
   p_ij = (0.2 k_i)(0.2 k_j) / sum_l 0.2 k_l (pairs inside a community get both terms); capped at 1.
C: Chung-Lu graph on the same nodes with expected degrees = F's realized degrees, no communities.
Both: simple, undirected, largest connected component kept. Seed 2026.
Output: results/sampled_target/factorial/{F,C}/graph.npz (scipy sparse adjacency) and nodes.npz
        (community, community size class, degree class, realized degree)
Run: .venv/bin/python -I scripts/factorial/make_graphs.py
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

OUT = Path(__file__).resolve().parents[2] / "results/sampled_target/factorial"
SEED, SIZES, KLOW, KHIGH, INSIDE = 2026, [3000, 3000] + [200] * 10, 4.0, 40.0, 0.8


def sample(P: np.ndarray, rng: np.random.Generator) -> sp.csr_array:
    upper = np.triu(rng.random(P.shape) < np.minimum(P, 1.0), 1)
    A = sp.csr_array(upper.astype(np.float64))
    return sp.csr_array(A + A.T)


def lcc(A: sp.csr_array, *attrs: np.ndarray):
    _, lab = connected_components(A, directed=False)
    keep = lab == np.bincount(lab).argmax()
    return sp.csr_array(A[keep][:, keep]), [a[keep] for a in attrs]


def main() -> None:
    rng = np.random.default_rng(SEED)
    comm = np.repeat(np.arange(len(SIZES)), SIZES)
    n = len(comm)
    k = np.where(rng.permutation(n) < n // 2, KLOW, KHIGH)
    w_in, w_out = INSIDE * k, (1 - INSIDE) * k
    P = np.outer(w_out, w_out) / w_out.sum()
    for c in range(len(SIZES)):
        m = comm == c
        P[np.ix_(m, m)] += np.outer(w_in[m], w_in[m]) / w_in[m].sum()
    A, (comm_f, k_f) = lcc(sample(P, rng), comm, k)
    small = np.array(SIZES)[comm_f] < 1000
    deg = np.asarray(A.sum(1)).ravel()
    for name, G, extra in (("F", A, dict(community=comm_f, small=small, high=k_f == KHIGH)),):
        (OUT / name).mkdir(parents=True, exist_ok=True)
        sp.save_npz(OUT / name / "graph.npz", sp.csr_matrix(G))
        np.savez(OUT / name / "nodes.npz", degree=deg, **extra)
    Pc = np.outer(deg, deg) / deg.sum()
    C, (deg_target,) = lcc(sample(Pc, np.random.default_rng(SEED + 1)), deg)
    (OUT / "C").mkdir(parents=True, exist_ok=True)
    sp.save_npz(OUT / "C" / "graph.npz", sp.csr_matrix(C))
    np.savez(OUT / "C" / "nodes.npz", degree=np.asarray(C.sum(1)).ravel(), expected_degree=deg_target)
    for name, G in (("F", A), ("C", C)):
        d = np.asarray(G.sum(1)).ravel()
        print(f"{name}: {G.shape[0]} nodes, {int(G.sum() / 2)} edges, degree min/median/max {d.min():.0f}/{np.median(d):.0f}/{d.max():.0f}")
    cells = {(s, h): int(((small == s) & ((k_f == KHIGH) == h)).sum()) for s in (True, False) for h in (False, True)}
    print("F cells (small community, high degree): node counts", cells)
    for s in (True, False):
        for h in (False, True):
            m = (small == s) & ((k_f == KHIGH) == h)
            print(f"  small={s!s:5} high={h!s:5}: realized degree median {np.median(deg[m]):.0f}")


if __name__ == "__main__":
    main()
