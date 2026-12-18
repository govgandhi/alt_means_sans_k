"""Three layers on the expected BA graph (seed 0, defaults): full-rank optimum, rank-100 optimum, Gensim.
Each balanced squared norm split into the gauge-free self-score x_ii = u_i.v_i and the mismatch (rest).
Gensim's score residual E = X - M decomposed into row offset + column offset + rest.
Run from the repo root: .venv/bin/python -I <this> LAYERS.npz GENSIM.npz
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
L = np.load(sys.argv[1])
G = np.load(sys.argv[2])
deg = L["degree"]
T = np.load(ROOT / "results/expected_graph/ba_s0/defaults/target.npy", mmap_mode="r")
M = np.log(np.asarray(T[0]) / np.asarray(T[1]))


def balanced(U, V):
    Lq, Lr = np.linalg.qr(U)
    _, Rr = np.linalg.qr(V)
    a, s, b = np.linalg.svd(Lr @ Rr.T)
    return ((Lq @ a) ** 2 * s).sum(1)


Ug, Vg = G["U"], G["V"]
l2_g, diag_g = balanced(Ug, Vg), np.einsum("ij,ij->i", Ug, Vg)
layers = {
    "full": (L["l2_full"], L["diagM"]),
    "rank100": (L["l2_d"], L["diag_d"]),
    "gensim": (l2_g, diag_g),
}
edges = np.unique(np.round(np.geomspace(5, deg.max() + 1, 12)))
bins = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:]) if ((deg >= lo) & (deg < hi)).sum() >= 10]
med = lambda x, m: float(np.median(x[m]))
print(f"{'degree':>9s} {'n':>5s} | " + " | ".join(f"{k:^23s}" for k in layers))
print(f"{'':>9s} {'':>5s} | " + " | ".join(f"{'|u|^2':>7s}{'x_ii':>8s}{'mism':>8s}" for _ in layers))
for lo, hi in bins:
    m = (deg >= lo) & (deg < hi)
    row = " | ".join(f"{med(l2, m):7.3f}{med(d, m):8.3f}{med(l2 - d, m):8.3f}" for l2, d in layers.values())
    print(f"{int(lo):4d}-{int(hi) - 1:<4d} {m.sum():5d} | {row}")

print("\nfull-rank x_ii = logit of return - log q_i - log K, per bin medians:")
for lo, hi in bins:
    m = (deg >= lo) & (deg < hi)
    print(f"  {int(lo):4d}-{int(hi) - 1:<4d} logit {med(L['logit'], m):7.3f}  -log q {med(L['degterm'], m):7.3f}  "
          f"-log K {-np.log(5):6.3f}  sum {med(L['diagM'], m):7.3f}")

X = Ug @ Vg.T
E = X - M
del X
w = np.asarray(T[0]) + np.asarray(T[1])          # pair weight in the loss
r = (E * w).sum(1) / w.sum(1)                     # weighted row offset (centre side)
c = (E * w).sum(0) / w.sum(0)                     # weighted column offset (context side)
rest = E - r[:, None] - c[None, :] + (E * w).sum() / w.sum()
tot = (E**2 * w).sum()
print(f"\nGensim score residual E = X - M: weighted RMS {np.sqrt(tot / w.sum()):.3f}; "
      f"share of weighted E^2 left after row+column offsets: {(rest**2 * w).sum() / tot:.3f}")
for lo, hi in bins:
    m = (deg >= lo) & (deg < hi)
    print(f"  {int(lo):4d}-{int(hi) - 1:<4d} row offset {med(r, m):+.3f}  column offset {med(c, m):+.3f}  "
          f"rest RMS {np.sqrt(np.median((rest[m]**2 * w[m]).sum(1) / w[m].sum(1))):.3f}  "
          f"self residual x_ii-M_ii {med(diag_g - L['diagM'], m):+.3f}")
np.savez(Path(sys.argv[2]).with_name("ba_compare_out.npz"), deg=deg, l2_g=l2_g, diag_g=diag_g, r=r, c=c)
