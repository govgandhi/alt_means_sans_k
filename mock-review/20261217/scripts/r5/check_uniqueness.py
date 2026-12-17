"""Full support (every J_ij > 0): is the rank-d minimizer unique?  Same graph/settings as
check_existence.py, W = diameter + 2. Five starts, tight L-BFGS; report each start's loss,
gradient norm, and per-node / bin-median spread of balanced norms, at d = 4, 8, 16."""
import numpy as np, networkx as nx
from scipy.optimize import minimize
exec(open("check_existence.py").read().split("for W in")[0].split('print("n", n')[0])
diam = nx.diameter(G); W = diam + 2
def counts(W):
    J = np.zeros((n, n))
    for r in range(1, W + 1):
        J += (L - r) * (pi[:, None] * np.linalg.matrix_power(P, r))
    J = J + J.T
    return J, k * pi[None, :] * (J.sum(1, keepdims=True) - J)
def sp(z): return np.logaddexp(0, z)
def lg(theta, J, N, d):
    U = theta[:n * d].reshape(n, d); V = theta[n * d:].reshape(n, d); X = U @ V.T
    Gm = (J + N) / (1 + np.exp(-X)) - J
    return (J * sp(-X) + N * sp(X)).sum(), np.concatenate([(Gm @ V).ravel(), (Gm.T @ U).ravel()])
def bal(U, V):
    qu, ru = np.linalg.qr(U); _, rv = np.linalg.qr(V); a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)
J, N = counts(W); deg = A.sum(1)
for d in (4, 8, 16):
    out = []
    for s in range(5):
        th0 = np.random.default_rng(10 + s).normal(0, 0.1, 2 * n * d)
        r = minimize(lg, th0, args=(J, N, d), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=20000, maxfun=40000, gtol=1e-10, ftol=1e-15))
        U = r.x[:n * d].reshape(n, d); V = r.x[n * d:].reshape(n, d)
        out.append((r.fun, np.linalg.norm(r.jac), bal(U, V)))
    f = np.array([o[0] for o in out]); nr = np.array([o[2] for o in out])
    best = f.min()
    same = np.abs(f - best) < 1e-6 * abs(best)
    per_node = np.ptp(nr[same], 0) / nr[same].mean(0) if same.sum() > 1 else np.zeros(n)
    bins = [deg == v for v in np.unique(deg)]
    med = np.array([[np.median(x[b]) for b in bins] for x in nr[same]]) if same.sum() > 1 else None
    print(f"d={d}: best loss {best:.4f}; losses-best {np.round(f - best, 6)}; grad norms {np.array([o[1] for o in out]).round(6)}")
    if same.sum() > 1:
        print(f"   among {same.sum()} starts at the best loss: max per-node spread {per_node.max():.4f}, "
              f"max bin-median spread {(np.ptp(med, 0) / med.mean(0)).max():.4f}")
