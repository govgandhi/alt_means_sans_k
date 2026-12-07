"""Count ordered negative pairs under Davison-Morgan-Ward (2024) node2vec/DeepWalk sampling.

Graph: 2-block DCSBM, theta in {0.5, 1, 2} (equal thirds), seed fixed.
Walks: DeepWalk (simple RW), start on a uniform edge (stationary), k+1 vertices, window 1.
Scheme A (their Eq. 11): for every ordered positive pair (centre X_t, context X_{t+-1}),
  draw l negatives ~ deg^alpha; record ordered pair (centre, negative).
Scheme B (their Eq. S105 / D&A Alg. 4): l negatives per walk vertex; record (walk vertex, negative).
Output: aggregated counts by (theta_centre, theta_negative) class, the ratio N(a,b)/N(b,a),
and the predictions from (i) ordered kernel theta_i theta_j^alpha, (ii) symmetric kernel (Eq. S9).
Run: python3 -I sim_davison_negatives.py [alpha=0.75]
"""
import sys
import numpy as np

rng = np.random.default_rng(20261114)
n, k, l, n_walks = 600, 9, 5, 200_000
alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.75
thetas = np.array([0.5, 1.0, 2.0])
theta_cls = rng.integers(0, 3, n)
theta = thetas[theta_cls]
block = rng.integers(0, 2, n)
P = np.array([[0.06, 0.01], [0.01, 0.06]])
prob = np.outer(theta, theta) * P[block][:, block]
A = np.triu(rng.random((n, n)) < np.clip(prob, 0, 1), 1)
A = A | A.T
keep = A.sum(1) > 0
A, theta, theta_cls = A[keep][:, keep], theta[keep], theta_cls[keep]
n = A.shape[0]
deg = A.sum(1).astype(float)
nbrs = [np.flatnonzero(A[i]) for i in range(n)]
uni = deg**alpha / (deg**alpha).sum()
cum_uni = np.cumsum(uni)

edges = np.argwhere(A)  # ordered edges: uniform over these = stationary start
starts = edges[rng.integers(0, len(edges), n_walks)]
walks = np.empty((n_walks, k + 1), dtype=int)
walks[:, :2] = starts
for t in range(2, k + 1):
    prev = walks[:, t - 1]
    walks[:, t] = [nbrs[v][rng.integers(len(nbrs[v]))] for v in prev]

# Scheme A: centre slots = each walk position once per neighbour-in-window
centre_A = np.concatenate([walks[:, :-1].ravel(), walks[:, 1:].ravel()])
# Scheme B: each walk vertex once
centre_B = walks.ravel()


def ordered_class_counts(centres: np.ndarray) -> np.ndarray:
    c = np.repeat(centres, l)
    negs = np.searchsorted(cum_uni, rng.random(c.size))
    negs = np.minimum(negs, n - 1)
    M = np.zeros((3, 3))
    np.add.at(M, (theta_cls[c], theta_cls[negs]), 1)
    return M


def report(name: str, M: np.ndarray) -> None:
    print(f"\n{name}: ordered counts N[centre class, negative class] (theta = {thetas.tolist()})")
    print(M.astype(int))
    # per-pair rate: divide by number of (i,j) node pairs in each class combination
    sizes = np.bincount(theta_cls, minlength=3).astype(float)
    rate = M / np.outer(sizes, sizes)
    print("per-pair rate / rate[1,1]:")
    print(np.round(rate / rate[1, 1], 3))
    # mean degree per class to build kernel predictions with actual degrees
    dbar = np.array([deg[theta_cls == c].mean() for c in range(3)])
    dalpha = np.array([(deg[theta_cls == c] ** alpha).mean() for c in range(3)])
    ordered = np.outer(dbar, dalpha)
    symmetric = ordered + ordered.T
    print("ordered-kernel prediction deg_i * deg_j^alpha (normalised):")
    print(np.round(ordered / ordered[1, 1], 3))
    print("symmetric-kernel prediction (Eq. S9 form, normalised):")
    print(np.round(symmetric / symmetric[1, 1], 3))
    print("asymmetry N(a,b)/N(b,a) observed vs ordered-pred vs symmetric-pred(=1):")
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        obs = rate[a, b] / rate[b, a]
        pred = ordered[a, b] / ordered[b, a]
        print(f"  theta {thetas[a]} vs {thetas[b]}: obs {obs:.3f}  ordered {pred:.3f}  symmetric 1.000")
    # node-level regression: log E[count(i,j)] ~ a log deg_i + b log deg_j
    return None


print(f"n={n}, mean deg={deg.mean():.1f}, alpha={alpha}, k={k}, l={l}, walks={n_walks}")
report("Scheme A (Eq. 11: l negatives per ordered positive pair, attached to centre)", ordered_class_counts(centre_A))
report("Scheme B (Eq. S105 / D&A Alg. 4: l negatives per walk vertex)", ordered_class_counts(centre_B))

# exact check of centre-marginal: P(walk vertex = i) proportional to deg_i (stationarity)
cnt = np.bincount(centre_B, minlength=n)
slope = np.polyfit(np.log(deg), np.log(cnt + 0.5), 1)[0]
print(f"\nlog(count as walk vertex) vs log(deg) slope = {slope:.3f} (stationary RW predicts 1)")
