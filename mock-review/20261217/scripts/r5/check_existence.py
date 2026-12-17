"""Does the rank-d minimizer of the expected loss (Eq. 2, exact sigmoid) exist at short windows?
Graph: connected Watts-Strogatz n=60 (diameter > 3), walks of L=40 tokens from the stationary
start, fixed window W, k=5, alpha=1, no subsampling, d=8. For each W, run L-BFGS from 3 starts
with growing iteration budgets and report the loss gap to the full-rank infimum, the most
negative score, and the spread of balanced centre norms across starts.
Prediction: if some pair has J_ij = 0 (graph distance > W), loss keeps falling while min score
-> -inf and norms do not settle (no minimizer); if every J_ij > 0, they converge."""
import numpy as np, networkx as nx
from scipy.optimize import minimize

G = nx.connected_watts_strogatz_graph(60, 4, 0.05, seed=2)
A = nx.to_numpy_array(G); n = len(A)
P = A / A.sum(1, keepdims=True); pi = A.sum(1) / A.sum()
diam = nx.diameter(G); L, k, d = 40, 5, 8
print("n", n, "diameter", diam)

def counts(W):
    J = np.zeros((n, n))
    for r in range(1, W + 1):
        Pr = np.linalg.matrix_power(P, r)
        J += (L - r) * (pi[:, None] * Pr)
    J = J + J.T
    N = k * pi[None, :] * (J.sum(1, keepdims=True) - J)
    return J, N

def sp(z): return np.logaddexp(0, z)
def loss_grad(theta, J, N):
    U = theta[:n * d].reshape(n, d); V = theta[n * d:].reshape(n, d)
    X = U @ V.T
    f = (J * sp(-X) + N * sp(X)).sum()
    Gm = (J + N) / (1 + np.exp(-X)) - J
    return f, np.concatenate([(Gm @ V).ravel(), (Gm.T @ U).ravel()])

def bal_norms(U, V):
    qu, ru = np.linalg.qr(U); _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)

for W in (1, 2, 3, diam, diam + 2):
    J, N = counts(W)
    zero = (J == 0).mean()
    with np.errstate(divide="ignore"):
        inf_full = float(np.where(J > 0, J * sp(-np.log(J / N)) + N * sp(np.log(J / N)), 0).sum())
    rows = []
    for budget in (300, 3000, 30000):
        norms, gaps, mins = [], [], []
        for s in range(3):
            th0 = np.random.default_rng(s).normal(0, 0.1, 2 * n * d)
            res = minimize(loss_grad, th0, args=(J, N), jac=True, method="L-BFGS-B",
                           options=dict(maxiter=budget, maxfun=2 * budget, gtol=1e-12, ftol=1e-16))
            U = res.x[:n * d].reshape(n, d); V = res.x[n * d:].reshape(n, d)
            norms.append(bal_norms(U, V)); gaps.append(res.fun - inf_full); mins.append((U @ V.T).min())
        norms = np.array(norms)
        spread = np.max(np.ptp(norms, axis=0) / norms.mean(0))
        rows.append(f"  iters {budget:6d}: loss - full-rank inf {np.mean(gaps):.4e}, min score {np.mean(mins):7.2f}, "
                    f"mean norm {norms.mean():.3f}, max per-node spread over starts {spread:.3f}")
    print(f"W={W}: share of pairs with J=0: {zero:.3f}")
    print("\n".join(rows))
