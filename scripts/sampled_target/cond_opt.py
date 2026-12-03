"""H2: are centre vectors quasi-static, i.e. at each moment near their best response to the current contexts?

For a snapshot (U(tau), V(tau)) of the smooth walk, each node's conditional optimum
    u_i^c(tau) = argmin_u  sum_j J_ij (-log s(A u.v_j + B)) + N_ij (-log s(-(A u.v_j + B)))
with V = V(tau) fixed, is a convex logistic regression in R^d; solved for all nodes at once by damped
Newton from u_i(tau). If centre vectors are quasi-static, u_i(tau) ~ u_i^c(tau), and the slow part of
training is the context vectors: the low-degree shortfall would then be inherited from contexts.
Measured per node: |u_i - u_i^c| / |u_i^c|, |u_i^c| / |u_i|, and the balanced norm ratio when U is
replaced by U^c (scores U^c V^T) against the walk's own.
Rule (written 2026-12-03, before running; train-window snapshots only, epochs 0.5, 1.0, 2.0, 2.5):
quasi-static holds for a degree bin if the median relative distance is <= 0.05 at every snapshot.
Inputs (GPU server): results/sampled_target/blog/defaults/{target.npy,opt_s0.npz},
                     results/sampled_target/blog/defaults/smooth/walk_K4000.npz
Output: results/sampled_target/blog/defaults/smooth/cond_opt.npz
Run: CUDA_VISIBLE_DEVICES=0 python -I scripts/sampled_target/cond_opt.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402

SMOOTH = blog.out("defaults") / "smooth"
EPOCHS = [0.5, 1.0, 2.0, 2.5]
NEWTON, BLOCK = 30, 1024


def balanced_norms(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def main() -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    dev, A, B = "cuda", blog.A_EFF, blog.B_EFF
    J, Nn = blog.load_target("defaults")
    Jt, Nt = torch.tensor(J, device=dev), torch.tensor(Nn, device=dev)
    del J, Nn
    opt = np.load(blog.out("defaults") / "opt_s0.npz", allow_pickle=True)
    nstar = balanced_norms(opt["U"], opt["V"])
    w = np.load(SMOOTH / "walk_K4000.npz")
    ep = w["progress"] * 5
    n, d = w["U"].shape[1:]
    out = {}
    for e in EPOCHS:
        t0 = time.perf_counter()
        s = int(np.argmin(np.abs(ep - e)))
        U = torch.tensor(w["U"][s], dtype=torch.float64, device=dev)
        V = torch.tensor(w["V"][s], dtype=torch.float64, device=dev)
        VV = (V[:, :, None] * V[:, None, :]).reshape(n, d * d)
        Uc = U.clone()
        for it in range(NEWTON):
            for i in range(0, n, BLOCK):
                sl = slice(i, i + BLOCK)
                xt = A * (Uc[sl] @ V.T) + B
                sp, sm = torch.sigmoid(xt), torch.sigmoid(-xt)
                g = -A * ((Jt[sl] * sm - Nt[sl] * sp) @ V)                       # gradient
                h = A * A * (Jt[sl] + Nt[sl]) * sp * sm
                H = (h @ VV).reshape(-1, d, d) + 1e-9 * torch.eye(d, device=dev, dtype=U.dtype)
                step = torch.linalg.solve(H, g[..., None])[..., 0]
                Uc[sl] -= step
            if it % 5 == 4:
                print(f"[cond e{e}] Newton {it + 1}, max step {float(step.abs().max()):.2e}, {time.perf_counter() - t0:.0f}s", flush=True)
        Un, Ucn = U.cpu().numpy(), Uc.cpu().numpy()
        Vn = V.cpu().numpy()
        nc = np.linalg.norm(Ucn, axis=1)
        out[f"e{e}_reldist"] = np.linalg.norm(Un - Ucn, axis=1) / nc
        out[f"e{e}_condnorm_over_norm"] = nc / np.linalg.norm(Un, axis=1)
        out[f"e{e}_ratio_walk"] = balanced_norms(Un, Vn) / nstar
        out[f"e{e}_ratio_cond"] = balanced_norms(Ucn, Vn) / nstar
        print(f"[cond e{e}] done, median rel dist {np.median(out[f'e{e}_reldist']):.3f}", flush=True)
    np.savez(SMOOTH / "cond_opt.npz", epochs=np.array(EPOCHS), **out)


if __name__ == "__main__":
    main()
