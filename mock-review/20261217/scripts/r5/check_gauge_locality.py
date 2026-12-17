"""Balanced norms (App. B) are not node-local: ||u_i||^2 = [(M M^T)^{1/2}]_ii depends on the other
rows of M.  (1) Two-row example.  (2) Blocks of identical score rows: balanced norm falls with the
block's multiplicity m as (||a||^2/m)^{1/4} although every row of M is the same length.
(3) App. B QR route equals the direct matrix square root."""
import numpy as np

def bal_direct(M):
    w, Q = np.linalg.eigh(M @ M.T)
    return np.sqrt(np.clip(np.diag(Q @ np.diag(np.sqrt(np.clip(w, 0, None))) @ Q.T), 0, None))

def bal_qr(U, V):
    qu, ru = np.linalg.qr(U); _, rv = np.linalg.qr(V); a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)

print("(1) M=[[1,0],[0,0]] -> node-1 norm", bal_direct(np.array([[1., 0], [0, 0]]))[0].round(4),
      "; M=[[1,0],[1,0]] -> node-1 norm", bal_direct(np.array([[1., 0], [1, 0]]))[0].round(4))

rng = np.random.default_rng(0)
ncols = 400
a = rng.normal(-1.5, 0.5, ncols); a[200:] = 0
b = rng.normal(-1.5, 0.5, ncols); b[:200] = 0; b *= np.linalg.norm(a) / np.linalg.norm(b)
for mA, mB in [(10, 10), (40, 10), (160, 10)]:
    M = np.vstack([np.tile(a, (mA, 1)), np.tile(b, (mB, 1))])
    nb = bal_direct(M)
    print(f"(2) block sizes A={mA:3d}, B={mB}: score-row norms {np.linalg.norm(a):.3f} = {np.linalg.norm(b):.3f}; "
          f"balanced norm A {nb[0]:.4f}, B {nb[-1]:.4f}, predicted (|a|^2/m)^(1/4): "
          f"{(np.linalg.norm(a)**2 / mA) ** 0.25:.4f}, {(np.linalg.norm(b)**2 / mB) ** 0.25:.4f}")

U, V = rng.normal(size=(300, 20)), rng.normal(size=(250, 20))
print("(3) App. B QR route vs direct sqrt(MM^T): max abs diff", float(np.abs(bal_qr(U, V) - bal_direct(U @ V.T)).max()))
