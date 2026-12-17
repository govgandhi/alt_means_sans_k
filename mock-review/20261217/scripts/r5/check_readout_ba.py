"""(1) Gensim's sigmoid table: training read-out vs loss-counter read-out (word2vec_inner.pyx
4.4.0, lines 225-236: update uses f = EXP_TABLE[int((x+6)*83)] for every label; the loss counter
uses LOG_TABLE[int((+-x+6)*83)], i.e. the table at -x for negatives).
(2) Expected-BA optimum norms (main.tex Sec. III.B, Fig. 1c: 1.304, 1.259, 1.275) from
networkx BA(1e4, 5), continuous q and kappa from expected counts (no integer tables).
(3) Raw-gauge non-uniqueness of the rank-one optimum when d > 1."""
import numpy as np, networkx as nx
from scipy.optimize import brentq

idx = np.arange(1000)
EXP = 1 / (1 + np.exp(-((idx / 1000 * 2 - 1) * 6)))
EXP = EXP.astype(np.float32)
def f_tab(x):  # Gensim's table sigmoid (inside |x| < 6)
    return EXP[np.int64((np.float32(x) + np.float32(6)) * 83)]

# (1) single free score with weights J (positive), N (negative), r = J/(J+N)
k = 5
for r_target in (1 / (1 + k), 0.1, 0.3):
    J, N = r_target, 1 - r_target
    exact = np.log(J / N)
    # Gensim's mean update J(1-f) - N f changes sign at a table step: locate the band
    xs = np.linspace(-6 + 1e-6, 6 - 1e-6, 2_000_001)
    upd = J * (1 - f_tab(xs)) - N * f_tab(xs)
    cross = xs[np.flatnonzero(np.diff(np.sign(upd)))[0]]
    train = (exact + 0.030) / 0.996                      # optimizer's read-out (step1.py, blog.py)
    sm = lambda z: 1 / (1 + np.exp(-z))
    # minimizer of the loss-counter surrogate  -J log s(0.996x-0.03) - N log s(-0.996x-0.03)
    counter = brentq(lambda x: J * (1 - sm(0.996 * x - 0.030)) - N * (1 - sm(-0.996 * x - 0.030)), -6, 6)
    print(f"r={r_target:.3f}: exact {exact:+.4f}  Gensim update sign change {cross:+.4f}  "
          f"train read-out {train:+.4f}  loss-counter argmin {counter:+.4f}")
x0 = -np.log(k)
for name, x in [("exact sigmoid (Qiu)", x0), ("train read-out", (x0 + 0.030) / 0.996)]:
    print(f"rank-one constant row {x:+.4f} -> balanced norm {np.sqrt(abs(x)):.4f}")
counter = brentq(lambda x: (1/6) * (1 - 1/(1+np.exp(-(0.996*x-0.03)))) - (5/6) * (1 - 1/(1+np.exp(-(-0.996*x-0.03)))), -6, 6)
print(f"loss-counter read-out: {counter:+.4f} -> norm {np.sqrt(abs(counter)):.4f}")

# (2) expected-BA optimum at the three settings, continuous tables
G = nx.barabasi_albert_graph(10_000, 5, seed=0)
deg = np.array([d for _, d in G.degree()], float)
pi = deg / deg.sum()
def kappa_of(t):
    if t == 0:
        return np.ones_like(pi)
    return np.minimum(1, (np.sqrt(pi / t) + 1) * t / pi)
settings = {"defaults": dict(alpha=0.75, t=1e-3), "Murray": dict(alpha=1.0, t=0.0), "S&W": dict(alpha=0.75, t=1e-4)}
for name, s in settings.items():
    kap = kappa_of(s["t"])
    p = pi * kap / (pi * kap).sum()
    q = pi ** s["alpha"] / (pi ** s["alpha"]).sum()
    xt = np.log(p / (k * q * (1 - p)))
    a = (xt + 0.030) / 0.996
    a_exact = xt
    print(f"{name:9s}: subsampled nodes {(kap < 1).sum():5d}; scores [{a.min():+.2f}, {a.max():+.2f}]; "
          f"norm (train read-out) {(np.mean(a**2))**0.25:.4f}; exact sigmoid {(np.mean(a_exact**2))**0.25:.4f}")

# (3) raw gauge: exact minimizers with arbitrary per-node centre norms
rng = np.random.default_rng(0)
n, d = 200, 8
a = rng.normal(-1.6, 0.3, n)
V = np.zeros((n, d)); V[:, 0] = a / np.linalg.norm(a) ** 0.5      # rank-one context factor
u0 = np.zeros(d); u0[0] = np.linalg.norm(a) ** 0.5 / 1.0
Z = np.zeros((n, d)); Z[:, 1:] = rng.normal(size=(n, d - 1)) * np.log1p(np.arange(n))[:, None]  # grows with "degree"
U = u0[None, :] + Z
M = U @ V.T
print("raw-gauge example: max|UV^T - 1 a^T| =", float(np.abs(M - np.outer(np.ones(n), a)).max()),
      "; raw centre norms range", np.linalg.norm(U, axis=1).min().round(3), "-", np.linalg.norm(U, axis=1).max().round(3))
w, Q = np.linalg.eigh(M @ M.T)
bal = np.sqrt(np.clip(np.diag(Q @ np.diag(np.sqrt(np.clip(w, 0, None))) @ Q.T), 0, None))
print("balanced norms of the same M: min", bal.min().round(4), "max", bal.max().round(4),
      "(should equal (|a|^2/n)^(1/4) =", round((a @ a / n) ** 0.25, 4), ")")
