"""H3: do rare nodes lag because their own centre vectors move slowly towards their best response?

From the smooth walk's state at epoch E0, evolve ONLY the centre vectors U with Gensim's average update
(dU = a S V / K per sub-step, as smooth_walk.py), while the context vectors V are prescribed:
  frozen   V = V(E0) throughout;
  tracked  V(tau) interpolated linearly in tau between the walk's own snapshots (the true contexts);
  optimal  V = the optimum's context vectors (opt_s0, balanced gauge) throughout, U from Gensim's start
           (E0 = 0) - a prediction that uses no training at all. Its schedule can be stretched over
           E_TOTAL epochs (Gensim's linear decay over E_TOTAL epochs, K sub-steps each) to predict longer
           training; with V fixed at the optimum each row is a convex problem whose minimizer is the
           optimal centre vector, so the infinite-time limit is the optimum (checked as a sanity test).
If 'tracked' reproduces the walk's U at later snapshots, centre dynamics is a per-node ODE driven by
the contexts, and each node's lag is set by its own row problem (counts J_i, N_i and the contexts).
Rule (written 2026-12-03, before running; train window only): with E0 = 1.0, 'tracked' predicts the
walk's balanced norm / optimal norm at epoch 2.5 within 0.02 in every degree bin.
Rule for 'optimal' (written 2026-12-03, before running): over the train window (epochs 0.5-2.5) the
predicted balanced norm / optimal norm (scores U V*^T) is within 0.03 of the walk's in every degree bin
below 100; only then is the held-out window (2.75-5) scored, with the same rule.
Inputs (GPU server): defaults/{target.npy,opt_s0.npz}, defaults/smooth/walk_K4000.npz
Output: defaults/smooth/centre_relax_{mode}_e{E0}.npz
Run: CUDA_VISIBLE_DEVICES=0 python -I scripts/sampled_target/centre_relax.py MODE E0 E1 [E_TOTAL K]
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402

SMOOTH = blog.out("defaults") / "smooth"
K, A0, A1, EPOCHS = 4000, 0.025, 0.0001, 5


def balanced_pair(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, bt = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s), qv @ bt.T * np.sqrt(s)


def main(mode: str, e0: float, e1: float, e_total: int = EPOCHS, k_sub: int = K) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    J, Nn = blog.load_target("defaults")
    Jt, Nt = torch.tensor(J, dtype=torch.float32, device=dev), torch.tensor(Nn, dtype=torch.float32, device=dev)
    del J, Nn
    tab = torch.sigmoid((torch.arange(1000, dtype=torch.float64) / 1000 * 2 - 1) * 6).float().to(dev)

    def update(U, V):
        x = U @ V.T
        st = tab[((x + 6) * 83).long().clamp(0, 999)]
        return torch.where(x.abs() < 6, Jt * (1 - st) - Nt * st, 0) @ V

    t0 = time.perf_counter()
    if mode == "optimal":
        opt = np.load(blog.out("defaults") / "opt_s0.npz", allow_pickle=True)
        _, Vstar = balanced_pair(opt["U"], opt["V"])
        V = torch.tensor(Vstar, dtype=torch.float32, device=dev)
        U = torch.tensor(np.load(SMOOTH / "init.npz")["U"], dtype=torch.float32, device=dev)
        total = e_total * k_sub
        marks = sorted({int(round(f * k_sub)) for f in np.arange(0, e_total + 1e-9, 0.1)} | {total})
        rec = dict(U=[U.cpu().numpy()], epoch=[0.0], tau=[0.0])
        tau = 0.0
        for step in range(total):
            a = A0 - (A0 - A1) * (step + 0.5) / total
            U += (a / k_sub) * update(U, V)
            tau += a / k_sub
            if step + 1 in marks:
                rec["U"].append(U.cpu().numpy()), rec["epoch"].append((step + 1) / k_sub), rec["tau"].append(tau)
                if (step + 1) % k_sub == 0:
                    print(f"[optimal E={e_total}] epoch {(step + 1) / k_sub:.1f}, {time.perf_counter() - t0:.0f}s", flush=True)
        # sanity limit: with V = V* each row is convex, so infinite time lands on the row minimizer;
        # found exactly by damped Newton (float64), it must equal the optimal centre vector U*
        Ul = U.double().clone()
        Vd, Jd, Nd = V.double(), Jt.double(), Nt.double()
        VV = (Vd[:, :, None] * Vd[:, None, :]).reshape(len(Vd), -1)
        dd = Vd.shape[1]
        for _ in range(40):
            for i in range(0, len(Ul), 1024):
                sl = slice(i, i + 1024)
                x = Ul[sl] @ Vd.T
                sp, sm = torch.sigmoid(x), torch.sigmoid(-x)
                g = -((Jd[sl] * sm - Nd[sl] * sp) @ Vd)
                H = ((Jd[sl] + Nd[sl]) * sp * sm @ VV).reshape(-1, dd, dd) + 1e-9 * torch.eye(dd, device=dev, dtype=Ul.dtype)
                Ul[sl] -= torch.linalg.solve(H, g[..., None])[..., 0]
        U = Ul
        np.savez_compressed(SMOOTH / f"centre_relax_optimal_E{e_total}_K{k_sub}.npz", Vstar=Vstar, U_limit=U.cpu().numpy(),
                            **{k_: np.array(v) for k_, v in rec.items()})
        return
    w = np.load(SMOOTH / "walk_K4000.npz")
    steps, ep = w["step"], w["progress"] * 5
    s0, s1 = int(np.argmin(np.abs(ep - e0))), int(np.argmin(np.abs(ep - e1)))
    Vs = [torch.tensor(w["V"][s], device=dev) for s in range(len(ep))]
    U = torch.tensor(w["U"][s0], device=dev)
    total = EPOCHS * K
    rec = dict(U=[w["U"][s0]], epoch=[ep[s0]])
    for k in range(s0, s1):
        for step in range(int(steps[k]), int(steps[k + 1])):
            a = A0 - (A0 - A1) * (step + 0.5) / total
            if mode == "frozen":
                V = Vs[s0]
            else:
                f = (step + 0.5 - steps[k]) / (steps[k + 1] - steps[k])
                V = (1 - f) * Vs[k] + f * Vs[k + 1]
            U += (a / K) * update(U, V)
        rec["U"].append(U.cpu().numpy()), rec["epoch"].append(ep[k + 1])
        print(f"[{mode} from e{e0}] at e{ep[k + 1]:.2f}, {time.perf_counter() - t0:.0f}s", flush=True)
    np.savez_compressed(SMOOTH / f"centre_relax_{mode}_e{e0:.2f}.npz", s0=s0, **{k_: np.array(v) for k_, v in rec.items()})


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], float(a[1]), float(a[2]), *(int(x) for x in a[3:5]))
