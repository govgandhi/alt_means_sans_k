"""App. A.3 validates the loss-counter read-out (negatives read at -x), but the optimizer
(step1.py, blog.py) minimizes the update-consistent read-out (negatives read at 1 - s(x~)).
How different are the two expected losses at the check's vector sets, and at the optimum?"""
import numpy as np, networkx as nx
G = nx.barabasi_albert_graph(500, 5, seed=0); A = nx.to_numpy_array(G); n = len(A)
P = A / A.sum(1, keepdims=True); L, W, k = 80, 5, 5
s = [np.full(n, 1 / n)]
for _ in range(L - 1): s.append(s[-1] @ P)
J = np.zeros((n, n))
for r in range(1, W + 1):
    Pr = np.linalg.matrix_power(P, r)
    for t in range(L - r): J += s[t][:, None] * Pr
J = 10 * n * (J + J.T); q = A.sum(1) / A.sum()
N = k * q[None, :] * (J.sum(1, keepdims=True) - J)
sp = lambda z: np.logaddexp(0, z)
def loss_counter(x): return (J * sp(-(0.996 * x - 0.030)) + N * sp(0.996 * x + 0.030)).sum()
def loss_update(x):  return (J * sp(-(0.996 * x - 0.030)) + N * sp(0.996 * x - 0.030)).sum()
rng = np.random.default_rng(1)
x_rand = rng.normal(0, 1, (n, n))
x_opt = (np.log(J / N) + 0.030) / 0.996
for name, x in [("random N(0,1) scores", x_rand), ("full-rank optimum of update read-out", x_opt)]:
    a, b = loss_counter(x), loss_update(x)
    print(f"{name}: counter {a:.1f}, update-consistent {b:.1f}, rel. diff {(a - b) / a * 100:+.2f}%")
