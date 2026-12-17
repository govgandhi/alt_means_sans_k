"""Line 180-181: 'Without the rank limit ... the center's frequency cancels.'  At rank d it does
not: scale node i's centre row of J and N by c (its frequency as a centre, conditional p(.|i) and
hence the unrestricted target row unchanged) and re-solve the rank-d problem. Same graph as
check_existence.py, W = diameter + 2 (full support), d = 4 (unique in check_uniqueness.py)."""
import numpy as np, networkx as nx
from scipy.optimize import minimize
exec(open("check_uniqueness.py").read().split("J, N = counts(W); deg")[0])
J0, N0 = counts(W); deg = A.sum(1); d = 4
X_full = np.log(J0 / N0)
for i in (int(np.argmin(deg)), int(np.argmax(deg))):
    res = []
    for c in (0.1, 1.0, 10.0):
        J, N = J0.copy(), N0.copy(); J[i] *= c; N[i] *= c
        assert np.allclose(np.log(J[i] / N[i]), X_full[i])  # unrestricted target row unchanged
        best = None
        for s in range(3):
            r = minimize(lg, np.random.default_rng(s).normal(0, 0.1, 2 * n * d), args=(J, N, d), jac=True,
                         method="L-BFGS-B", options=dict(maxiter=20000, maxfun=40000, gtol=1e-10, ftol=1e-15))
            if best is None or r.fun < best.fun: best = r
        U = best.x[:n * d].reshape(n, d); V = best.x[n * d:].reshape(n, d)
        M = U @ V.T
        res.append((c, bal(U, V)[i], np.linalg.norm(M[i] - X_full[i]) / np.linalg.norm(X_full[i])))
    print(f"node {i} (degree {deg[i]:.0f}): " + "; ".join(
        f"c={c:g}: balanced norm {b:.4f}, rel. row error vs unrestricted target {e:.3f}" for c, b, e in res))
