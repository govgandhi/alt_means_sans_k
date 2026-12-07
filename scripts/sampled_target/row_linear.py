"""H5: closed form for each node's own approach: linear relaxation with its own row curvature.

With contexts V fixed, node i's centre vector follows Gensim's average update of its own row,
du/dtau ~ -(H_i / A) (u - u_i^*), where H_i = A^2 sum_j (J_ij + N_ij) s(xt_ij) s(-xt_ij) v_j v_j^T is
the curvature of row i's expected loss at its minimizer u_i^* (xt = A u_i^* . v_j + B). Then
    u_i(tau) = u_i^* + expm(-(tau - tau0) H_i / A) (u_i(tau0) - u_i^*).
Closed form per node (one 100x100 eigendecomposition each); no fitted constants.
Tests (rule written 2026-12-03, before running; train window only):
  T-a  contexts = optimum (V*), from Gensim's start: matches the exact row dynamics (centre_relax
       'optimal') at epochs 0.5-2.5 within 0.02 in every degree bin below 100;
  T-b  contexts = the walk's V(0.5), from the walk's U(0.5): matches the walk at epoch 2.5 within 0.02
       in every degree bin below 32 (the range where freezing contexts at 0.5 is exact to 0.02).
Inputs (GPU server): defaults/{target.npy,opt_s0.npz}, defaults/smooth/{walk_K4000.npz,init.npz}
Output: defaults/smooth/row_linear_{case}.npz (centre vectors at the walk's snapshot taus)
Run: CUDA_VISIBLE_DEVICES=0 python -I scripts/sampled_target/row_linear.py CASE   (CASE = opt | e0.5)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402

SMOOTH = blog.out("defaults") / "smooth"


def balanced_pair(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, bt = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s), qv @ bt.T * np.sqrt(s)


def main(case: str) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    dev, A, B = "cuda", blog.A_EFF, blog.B_EFF
    J, Nn = blog.load_target("defaults")
    Jt, Nt = torch.tensor(J, device=dev), torch.tensor(Nn, device=dev)
    del J, Nn
    w = np.load(SMOOTH / "walk_K4000.npz")
    taus = w["sum_alpha"]
    if case == "opt":
        opt = np.load(blog.out("defaults") / "opt_s0.npz", allow_pickle=True)
        _, Vn = balanced_pair(opt["U"], opt["V"])
        U0, tau0 = np.load(SMOOTH / "init.npz")["U"], 0.0
    else:
        s0 = int(np.argmin(np.abs(w["progress"] * 5 - float(case[1:]))))
        Vn, U0, tau0 = w["V"][s0].astype(np.float64), w["U"][s0].astype(np.float64), float(taus[s0])
    V = torch.tensor(Vn, dtype=torch.float64, device=dev)
    n, d = V.shape
    VV = (V[:, :, None] * V[:, None, :]).reshape(n, d * d)
    # row minimizers u_i^* (damped Newton from the start state) and their curvature H_i
    Ustar = torch.tensor(U0, dtype=torch.float64, device=dev)
    for _ in range(40):
        for i in range(0, n, 1024):
            sl = slice(i, i + 1024)
            xt = A * (Ustar[sl] @ V.T) + B
            sp, sm = torch.sigmoid(xt), torch.sigmoid(-xt)
            g = -A * ((Jt[sl] * sm - Nt[sl] * sp) @ V)
            H = (A * A * (Jt[sl] + Nt[sl]) * sp * sm @ VV).reshape(-1, d, d) + 1e-9 * torch.eye(d, device=dev, dtype=V.dtype)
            Ustar[sl] -= torch.linalg.solve(H, g[..., None])[..., 0]
    lam, Q = [], []
    for i in range(0, n, 1024):
        sl = slice(i, i + 1024)
        xt = A * (Ustar[sl] @ V.T) + B
        H = (A * A * (Jt[sl] + Nt[sl]) * torch.sigmoid(xt) * torch.sigmoid(-xt) @ VV).reshape(-1, d, d) / A
        l_, q_ = torch.linalg.eigh(H)
        lam.append(l_), Q.append(q_)
    lam, Q = torch.cat(lam), torch.cat(Q)
    dlt = torch.einsum("nij,ni->nj", Q, torch.tensor(U0, device=dev) - Ustar)  # deviation in eigenbasis
    later = [s for s in range(len(taus)) if taus[s] >= tau0 - 1e-12]
    Ut = [(Ustar + torch.einsum("nij,nj->ni", Q, torch.exp(-(float(taus[s]) - tau0) * lam) * dlt)).cpu().numpy() for s in later]
    np.savez_compressed(SMOOTH / f"row_linear_{case}.npz", snaps=np.array(later), U=np.array(Ut), V=Vn,
                        Ustar=Ustar.cpu().numpy(), lam=lam.cpu().numpy())
    print(f"[row_linear {case}] done; median smallest/largest row curvature {float(lam[:, 0].median()):.3g} / {float(lam[:, -1].median()):.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
