"""Numerically check Kojaku et al. (Nat. Commun. 2024) Methods Eqs. (5)-(9).

Builds a sampled 2-block DCSBM (seed fixed), forms R_hat (Eq. 5), and checks:
  1) Eq. (7): R_hat == D^{-1/2} Gamma diag(phi) Gamma^T D^{-1/2}, Gamma = eigvecs of L = I - D^{-1/2} A D^{-1/2}
  2) which rescaling of Gamma is an eigenbasis of what: R_hat D, D R_hat, R_hat itself
  3) degree dependence of row norms of the rank-C factors D^{-1/2} Gamma phi^{1/2} vs D^{1/2} Gamma phi^{1/2}
Run: python3 -I check_kojaku_eq7_eq9.py
"""
import numpy as np

rng = np.random.default_rng(7)
n, T, C = 400, 10, 2
theta = rng.choice([0.5, 1.0, 2.0], n)
g = rng.integers(0, 2, n)
B = np.array([[0.08, 0.01], [0.01, 0.08]])
Pm = np.clip(np.outer(theta, theta) * B[g][:, g], 0, 1)
A = np.triu(rng.random((n, n)) < Pm, 1).astype(float)
A = A + A.T
keep = A.sum(1) > 0
A, theta, g = A[keep][:, keep], theta[keep], g[keep]
n = len(A)
k = A.sum(1)
m = k.sum() / 2
Dm, Dp, Dinv = np.diag(k**-0.5), np.diag(k**0.5), np.diag(1 / k)

Pt = Dinv @ A
R = (2 * m / T) * sum(np.linalg.matrix_power(Pt, t) for t in range(1, T + 1)) @ Dinv - np.ones((n, n))

Lsym = np.eye(n) - Dm @ A @ Dm
lam, Gam = np.linalg.eigh(Lsym)
phi = np.where(np.abs(lam) < 1e-9, 0.0, (2 * m / T) * sum((1 - lam) ** t for t in range(1, T + 1)))
R7 = Dm @ Gam @ np.diag(phi) @ Gam.T @ Dm
print(f"Eq.7 max |R_hat - D^-1/2 G phi G^T D^-1/2| = {np.abs(R - R7).max():.2e} (scale {np.abs(R).max():.1f})")
alt = Dp @ Gam @ np.diag(phi) @ Gam.T @ Dp
print(f"same with D^+1/2 on both sides:              {np.abs(R - alt).max():.2e}")

Xm, Xp = Dm @ Gam, Dp @ Gam
res = lambda M, X: np.abs(M @ X - X * phi).max() / np.abs(X * phi).max()
print(f"R_hat D  X = X phi with X = D^-1/2 Gamma: rel resid {res(R @ np.diag(k), Xm):.2e}")
print(f"D R_hat  X = X phi with X = D^+1/2 Gamma: rel resid {res(np.diag(k) @ R, Xp):.2e}")
print(f"R_hat    X = X phi with X = D^+1/2 Gamma: rel resid {res(R, Xp):.2e}")
print(f"R_hat    X = X phi with X = D^-1/2 Gamma: rel resid {res(R, Xm):.2e}")

top = np.argsort(-phi)[:C]
print(f"top-{C} phi: {phi[top].round(2)}, lambda: {lam[top].round(3)}")
for name, X in [("D^-1/2 Gamma", Xm), ("D^+1/2 Gamma", Xp)]:
    F = X[:, top] * np.sqrt(phi[top])
    norms = np.linalg.norm(F, axis=1)
    slope = np.polyfit(np.log(k), np.log(norms), 1)[0]
    print(f"{name}: log row-norm vs log degree slope = {slope:+.3f}; mean norm by theta "
          + ", ".join(f"{t}:{norms[theta == t].mean():.3f}" for t in [0.5, 1.0, 2.0]))
