"""Independent check of main.tex Eqs. (3), (4), (A2)-(A3) (= supp. S1-S2).

Brute force: enumerate every walk of L tokens on a small weighted graph (non-uniform start s0),
every keep pattern (token of node x kept with prob kappa_x, one node with kappa = 0 as a
min_count drop), and every reduced-window draw b_p ~ U{0..W-1} for each kept position, exactly
as gensim 4.4.0 train_batch_sg does: window at kept position p is W - b_p, and for each other
kept position p' with |p - p'| <= W - b_p it trains (input = token at p', output = token at p).
Negatives: k draws from q per positive pair, a draw equal to the output is skipped (not redrawn).
Formula: written from the paper's text, not from the repo's target.py.
"""
import itertools
import numpy as np

rng = np.random.default_rng(3)
n, L = 4, 5
A = np.array([[0, 2, 1, 0], [2, 0, 1, 1], [1, 1, 0, 3], [0, 1, 3, 1.0]])  # weighted, one self-loop
P = A / A.sum(1, keepdims=True)
s0 = np.array([0.1, 0.2, 0.3, 0.4])
kappa = np.array([0.9, 0.5, 0.0, 0.7])   # node 2 dropped (min_count), others subsampled
q = np.array([0.3, 0.45, 0.0, 0.25])     # negatives never draw a dropped node
k, nw = 3, 1.0


def brute(W, shrink):
    J = np.zeros((n, n))
    for walk in itertools.product(range(n), repeat=L):
        pw = s0[walk[0]] * np.prod([P[a, b] for a, b in zip(walk[:-1], walk[1:])])
        if pw == 0:
            continue
        for keep in itertools.product((0, 1), repeat=L):
            pk = np.prod([kappa[x] if c else 1 - kappa[x] for x, c in zip(walk, keep)])
            if pk == 0:
                continue
            kept = [x for x, c in zip(walk, keep) if c]
            m = len(kept)
            draws = itertools.product(range(W), repeat=m) if shrink else [(0,) * m]
            pb = (1 / W) ** m if shrink else 1.0
            for b in draws:
                for p in range(m):          # output (Gensim's loop "center")
                    for pp in range(m):     # input (Gensim's loop "context")
                        if pp != p and abs(p - pp) <= W - b[p]:
                            J[kept[pp], kept[p]] += pw * pk * pb
    J *= nw
    Nn = np.zeros((n, n))
    for i in range(n):
        for o in range(n):  # positive pair (input i, output o): k draws, skip draw == o
            Nn[i] += J[i, o] * k * q * (np.arange(n) != o)
    return J, Nn


def formula(W, shrink):
    rho = np.array([(W + 1 - r) / W if shrink else 1.0 for r in range(1, W + 1)])
    s = [s0]
    for _ in range(L - 1):
        s.append(s[-1] @ P)
    Tk, Td = P @ np.diag(kappa), P @ np.diag(1 - kappa)
    E = {0: np.eye(n)}           # E^{(g-1)}_m, starting at g-1 = 0
    Jp = np.zeros((n, n))
    for g in range(1, L):
        head = sum(s[a] for a in range(0, L - g))      # sum_{a=0}^{L-1-g} s_a
        for m in range(W):
            if m in E:
                Jp += rho[m] * (head * kappa)[:, None] * (E[m] @ Tk)
        new = {}
        for m, e in E.items():
            new[m] = new.get(m, 0) + e @ Td
            new[m + 1] = new.get(m + 1, 0) + e @ Tk
        E = new
    J = nw * (Jp + Jp.T)
    Nn = k * q[None, :] * (J.sum(1, keepdims=True) - J)
    return J, Nn


def formula_nodeletion(W, shrink):  # Eq. (3) of main.tex (kappa = 1)
    rho = np.array([(W + 1 - r) / W if shrink else 1.0 for r in range(1, W + 1)])
    s = [s0]
    for _ in range(L - 1):
        s.append(s[-1] @ P)
    J = np.zeros((n, n))
    for r in range(1, W + 1):
        Pr = np.linalg.matrix_power(P, r)
        for t in range(0, L - r):
            J += rho[r - 1] * (s[t][:, None] * Pr + (s[t][:, None] * Pr).T)
    return nw * J


for W, shrink in [(2, False), (2, True), (3, True), (4, True)]:
    Jb, Nb = brute(W, shrink)
    Jf, Nf = formula(W, shrink)
    print(f"W={W} shrink={shrink}: max rel err J {np.abs(Jf - Jb).max() / Jb.max():.2e}, "
          f"N {np.abs(Nf - Nb).max() / Nb.max():.2e}, J symmetric {np.allclose(Jb, Jb.T)}")
# kappa = 1 reduction to Eq. (3)
kappa_save = kappa.copy(); kappa[:] = 1.0
for W, shrink in [(2, True), (3, False)]:
    Jb, _ = brute(W, shrink)
    print(f"kappa=1, W={W} shrink={shrink}: Eq.(3) vs brute max rel err "
          f"{np.abs(formula_nodeletion(W, shrink) - Jb).max() / Jb.max():.2e}")
