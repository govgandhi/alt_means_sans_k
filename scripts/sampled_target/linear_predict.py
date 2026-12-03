"""H1: is the approach to the optimum linear relaxation governed by the loss's curvature at the optimum?

Prediction (no fitted constants): from the smooth walk's state at a start snapshot tau0, propagate the
deviation from the optimum with the linearized dynamics
    d delta / d tau = -(H / A_EFF) delta,     delta(tau) = expm(-(tau - tau0) H / A_EFF) delta(tau0)
where H is the Hessian of the expected loss E[L] in (U, V) at the optimum (opt_s0, balanced gauge) and
tau = sum of step sizes (per corpus). Gensim's average update is -grad E[L] / A_EFF up to its sigmoid
table (t1_gradient.py), and gradient flow from Gensim's start keeps U^T U - V^T V ~ 0, so the walk stays
near the balanced gauge; the state is put in balanced form and rotated onto the optimum (one orthogonal
Q on both factors, scores unchanged) before delta is taken.
HVP, analytic: x = U V^T, l'(x) = -A (J s(-xt) - N s(xt)), l''(x) = A^2 (J + N) s(xt) s(-xt), xt = A x + B;
  H (dU, dV) = (l'' o dX) V + l' dV,  (l'' o dX)^T U + l'^T dU,   dX = dU V^T + U dV^T.
expm acts through Lanczos (full reorthogonalization, M vectors) on chunks of length CHUNK / lambda_max, so
each chunk's exponent spans at most CHUNK; convergence is checked by halving CHUNK and raising M.

Sanity checks on every run (written 2026-12-03): (i) the infinite-time limit of the prediction lands on
the optimum, every node's norm ratio within 0.01 of 1 and median off-optimum part < 0.02; (ii) no Ritz
value of H below -1e-6 x the largest (the optimum is a minimum, not a saddle). A run failing either is
not scored.

Train / test split of the 5-epoch smooth walk (walk_K4000.npz, 27 snapshots): train = epochs 0-2.5,
test = epochs 2.75-5. Hypotheses are judged on train; the test window is scored once.
Pass rule (written 2026-12-03, before running): from tau0 = epoch 1.0, the predicted balanced norm /
optimal norm at epoch 2.5 (train) is within 0.02 of the walk in every degree bin (4 per decade, >= 10
nodes), and beats persistence (state frozen at tau0) by at least a factor 3 in every bin where
persistence is off by more than 0.01. Only if that passes: the same rule from tau0 = epoch 2.5 to
epoch 5 (test), and from epoch 1.0 to epoch 5.
Inputs (GPU server): results/sampled_target/blog/defaults/{target.npy,opt_s0.npz,setup.npz},
                     results/sampled_target/blog/defaults/smooth/walk_K4000.npz
Output: results/sampled_target/blog/defaults/smooth/linear_from_e{E}_M{M}_C{CHUNK}.npz (per-node ratio, par, perp)
Run: CUDA_VISIBLE_DEVICES=0 python -I scripts/sampled_target/linear_predict.py EPOCH0 M CHUNK
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402

SMOOTH = blog.out("defaults") / "smooth"
M_INF = 300  # Lanczos vectors for the infinite-time sanity limit


def balanced_pair(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, bt = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s), qv @ bt.T * np.sqrt(s)


def main(epoch0: float, M: int, CHUNK: float) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    dev, A, B = "cuda", blog.A_EFF, blog.B_EFF
    J, Nn = blog.load_target("defaults")
    Jt, Nt = torch.tensor(J, device=dev), torch.tensor(Nn, device=dev)
    del J, Nn
    opt = np.load(blog.out("defaults") / "opt_s0.npz", allow_pickle=True)
    Us, Vs = balanced_pair(opt["U"], opt["V"])
    nstar = np.linalg.norm(Us, axis=1)
    U0t, V0t = torch.tensor(Us, device=dev), torch.tensor(Vs, device=dev)
    xt = A * (U0t @ V0t.T) + B
    l1 = -A * (Jt * torch.sigmoid(-xt) - Nt * torch.sigmoid(xt))
    l2 = A * A * (Jt + Nt) * torch.sigmoid(xt) * torch.sigmoid(-xt)
    del xt
    n, d = Us.shape

    def hv(v: torch.Tensor) -> torch.Tensor:  # v: (2 n d,) -> (H / A) v
        dU, dV = v[: n * d].view(n, d), v[n * d:].view(n, d)
        dG = l2 * (dU @ V0t.T + U0t @ dV.T)
        return torch.cat([(dG @ V0t + l1 @ dV).ravel(), (dG.T @ U0t + l1.T @ dU).ravel()]) / A

    def expm_act(v: torch.Tensor, t: float) -> torch.Tensor:  # exp(-t H/A) v by Lanczos
        beta0 = torch.linalg.norm(v)
        Q = torch.zeros(M, v.numel(), device=dev, dtype=v.dtype)
        al, be = torch.zeros(M, device=dev, dtype=v.dtype), torch.zeros(M, device=dev, dtype=v.dtype)
        q = v / beta0
        m = M
        for k in range(M):
            Q[k] = q
            w = hv(q)
            al[k] = q @ w
            w = w - Q[: k + 1].T @ (Q[: k + 1] @ w)
            w = w - Q[: k + 1].T @ (Q[: k + 1] @ w)
            if k + 1 < M:
                be[k] = torch.linalg.norm(w)
                if be[k] < 1e-12 * beta0:
                    m = k + 1
                    break
                q = w / be[k]
        T = torch.diag(al[:m]) + torch.diag(be[: m - 1], 1) + torch.diag(be[: m - 1], -1)
        lam, S = torch.linalg.eigh(T)
        c = S @ (torch.exp(-t * lam) * S[0])
        return beta0 * (Q[:m].T @ c), lam

    w = np.load(SMOOTH / "walk_K4000.npz")
    ep = w["progress"] * 5
    s0 = int(np.argmin(np.abs(ep - epoch0)))
    Ub, Vb = balanced_pair(w["U"][s0].astype(np.float64), w["V"][s0].astype(np.float64))
    p, _, q = np.linalg.svd(Ub.T @ Us)
    Q = p @ q
    delta0 = torch.tensor(np.concatenate([(Ub @ Q - Us).ravel(), (Vb @ Q - Vs).ravel()]), device=dev)
    out = dict(ratio=[], par=[], perp=[], epoch=[], tau=[])
    t0 = time.perf_counter()
    lam_max = float(expm_act(torch.randn_like(delta0), 0.0)[1].max()) * 1.05
    h_max = CHUNK / lam_max
    delta, tau_prev = delta0, float(w["sum_alpha"][s0])
    def split(delta: torch.Tensor) -> tuple[np.ndarray, ...]:
        dU, dV = delta[: n * d].view(n, d).cpu().numpy(), delta[n * d:].view(n, d).cpu().numpy()
        Up, _ = balanced_pair(Us + dU, Vs + dV)
        pp, _, qq = np.linalg.svd(Up.T @ Us)
        Up = Up @ (pp @ qq)
        par = (Up * Us).sum(1) / nstar**2
        return np.linalg.norm(Up, axis=1) / nstar, par, np.linalg.norm(Up - par[:, None] * Us, axis=1) / nstar

    for s in range(s0, len(ep)):
        dt = float(w["sum_alpha"][s]) - tau_prev
        nch = int(np.ceil(dt / h_max)) if dt > 0 else 0
        for _ in range(nch):
            delta = expm_act(delta, dt / nch)[0]
        tau_prev = float(w["sum_alpha"][s])
        for k, v in zip(("ratio", "par", "perp"), split(delta)):
            out[k].append(v)
        out["epoch"].append(ep[s]), out["tau"].append(w["sum_alpha"][s])
        print(f"[linear from e{ep[s0]:.2f}] to e{ep[s]:.2f} ({nch} chunks), {time.perf_counter() - t0:.0f}s", flush=True)
    # Sanity limit: infinite time keeps only the zero-curvature (gauge) part of delta0, so the
    # prediction must land on the optimum; negative curvature would mean the optimum is a saddle.
    big = M_INF
    Mkeep, M = M, big
    _, lam = expm_act(delta0, 0.0)
    delta_inf, _ = expm_act(delta0, 1e6 / max(float(lam[lam > 1e-6 * lam.max()].min()), 1e-12))
    M = Mkeep
    r_inf, p_inf, q_inf = split(delta_inf)
    lam_np = lam.cpu().numpy()
    print(f"[limit] median ratio {np.median(r_inf):.4f} (max |1-ratio| {np.abs(1 - r_inf).max():.4f}), "
          f"median off part {np.median(q_inf):.4f}, smallest Ritz value {lam_np.min():.3g} of max {lam_np.max():.3g}", flush=True)
    np.savez(SMOOTH / f"linear_from_e{ep[s0]:.2f}_M{Mkeep}_C{CHUNK:g}.npz", M=Mkeep, chunk=CHUNK, lam_max=lam_max,
             ritz_inf=lam_np, ratio_inf=r_inf, par_inf=p_inf, perp_inf=q_inf, **{k: np.array(v) for k, v in out.items()})


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
