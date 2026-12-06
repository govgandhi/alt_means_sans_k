"""Exact (no sampling) check of target.expected_counts with subsampling.

On a tiny graph, enumerate every walk of L tokens, every keep/delete pattern, and every
window draw, weight each by its probability, and add up the Gensim pairs exactly
(rules as in check_subsampling_counts.py: deletion before windowing, window W - b with b
uniform on {0..W-1}, input = window token, output = center). Negatives follow exactly as
k q_j (M_i - J_ij) per pair, enumerated over the same outcomes.
Graph: 4-node path plus a chord (degrees 2,3,2,1... see EDGES), L = 5, W = 2, random kappa
including 0 and 1, non-uniform start. Pass rule (fixed before running): max relative
difference of every entry < 1e-10, for fixed and shrinking windows.
Output: results/sampled_target/subsampling_exact.json
Run: .venv/bin/python -I scripts/sampled_target/check_subsampling_exact.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from target import expected_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sampled_target/subsampling_exact.json"
EDGES = [(0, 1), (1, 2), (2, 3), (0, 2), (3, 4)]
N, L, W, K = 5, 5, 2, 3
KAPPA = np.array([0.7, 0.35, 1.0, 0.55, 0.0])
S0 = np.array([0.1, 0.3, 0.2, 0.25, 0.15])
Q = np.array([0.3, 0.1, 0.25, 0.35, 0.0])


def brute(A: np.ndarray, shrink: bool) -> tuple[np.ndarray, np.ndarray]:
    P = A / A.sum(1, keepdims=True)
    J, Nn = np.zeros((N, N)), np.zeros((N, N))
    draws = list(itertools.product(range(W), repeat=L)) if shrink else [(0,) * L]
    pd = 1 / len(draws)
    for walk in itertools.product(range(N), repeat=L):
        pw = S0[walk[0]] * np.prod([P[walk[t], walk[t + 1]] for t in range(L - 1)])
        if pw == 0:
            continue
        for keep in itertools.product((0, 1), repeat=L):
            pk = np.prod([KAPPA[v] if c else 1 - KAPPA[v] for v, c in zip(walk, keep)])
            if pk == 0:
                continue
            kept = [v for v, c in zip(walk, keep) if c]
            for b in draws:
                for c_pos, center in enumerate(kept):
                    win = W - b[c_pos]
                    for j_pos in range(max(0, c_pos - win), min(len(kept), c_pos + win + 1)):
                        if j_pos == c_pos:
                            continue
                        w = pw * pk * pd
                        inp = kept[j_pos]
                        J[inp, center] += w
                        Nn[inp] += w * K * Q
                        Nn[inp, center] -= w * K * Q[center]
    return J, Nn


def main() -> None:
    A = np.zeros((N, N))
    for i, j in EDGES:
        A[i, j] = A[j, i] = 1
    res = {}
    for shrink in (False, True):
        Jb, Nb = brute(A, shrink)
        Jf, Nf = expected_counts(sp.csr_array(A), Q, KAPPA, 1, L, W, K, shrink, s0=S0)
        Jf, Nf = Jf / N, Nf / N  # expected_counts scales by R * n walks; brute force is one walk
        rel = lambda a, b: float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
        res["shrink" if shrink else "fixed"] = dict(J_max_rel=rel(Jf, Jb), N_max_rel=rel(Nf, Nb))
    res["passed"] = all(v[x] < 1e-10 for v in res.values() for x in ("J_max_rel", "N_max_rel"))
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
