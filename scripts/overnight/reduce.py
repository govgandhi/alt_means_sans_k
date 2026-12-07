"""Reduce the overnight runs to per-node arrays for plotting and the frozen pass rules (analysis/overnight_spec.md).

Per (graph, setting), from the accepted optimum opt_s0.npz, the target and spec.npz:
  lam      per-pair curvature at the optimum, lam_i = u_i^T H_i u_i / (|u_i|^2 M_i) in the balanced split, with
           H_i = sum_j (J_ij + N_ij) A^2 s(x~) s(-x~) v_j v_j^T, x~ = A_EFF x + B_EFF (the solver's effective
           sigmoid, blog.solver_loss), M_i = sum_j J_ij (positive pair weight)
  opt_loss expected loss of the optimum (blog.solver_loss)
Per epoch count E, over the 5 seeds (median per node):
  r        trained balanced length / optimal length at every record point
  par      part along the optimal vector / optimal length
  clock    c_i = sum over chunks of (mean step size) x (pairs updating node i in that chunk), counted from
           epoch 0.5 (chunk overlap with [0.5, E] weights each chunk; chunk pairs = epoch pairs / C)
  t        epoch time of each record point
  loss     expected loss of the final vectors, per seed
Output: OUT/SETTING/reduced.npz
Run (ash, one GPU): BLOG_OUT=... BLOG_GRAPH=... python -I scripts/overnight/reduce.py SETTING
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampled_target"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402
from train_run import A0, A1  # noqa: E402

EPOCHS, SEEDS = (5, 10, 15, 20), range(5)


def balanced_pair(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, bt = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s), qv @ bt.T * np.sqrt(s)


def curvature(J: np.ndarray, Nn: np.ndarray, U: np.ndarray, V: np.ndarray) -> np.ndarray:
    Vt = torch.tensor(V, dtype=torch.float64, device="cuda")
    num = np.zeros(len(U))
    for i in range(0, len(U), 2000):
        x = torch.tensor(U[i:i + 2000], dtype=torch.float64, device="cuda") @ Vt.T
        xt = blog.A_EFF * x + blog.B_EFF
        w = torch.tensor(J[i:i + 2000] + Nn[i:i + 2000], device="cuda")
        num[i:i + 2000] = (w * blog.A_EFF**2 * torch.sigmoid(xt) * torch.sigmoid(-xt) * x**2).sum(1).cpu().numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / ((U**2).sum(1) * J.sum(1))


def clock(pairs: np.ndarray, E: int, C: int) -> np.ndarray:
    total, alpha = E * C, lambda f: A0 - (A0 - A1) * f  # noqa: E731
    c = [np.zeros(pairs.shape[1])]
    for k in range(1, total + 1):
        t0, t1 = (k - 1) / C, k / C
        w = max(0.0, t1 - max(t0, 0.5)) / (t1 - t0)
        c.append(c[-1] + w * (alpha((k - 1) / total) + alpha(k / total)) / 2 * pairs[(k - 1) // C] / C)
    return np.array(c)


def main(setting: str) -> None:
    o = blog.out(setting)
    J, Nn = blog.load_target(setting)
    opt = np.load(o / "opt_s0.npz", allow_pickle=True)
    lam = curvature(J, Nn, *balanced_pair(opt["U"].astype(np.float64), opt["V"].astype(np.float64)))
    opt_loss = blog.solver_loss(J, Nn, opt["U"].astype(np.float64), opt["V"].astype(np.float64))["loss"]
    spec = np.load(o / "spec.npz")
    out = dict(degree=np.load(o / "setup.npz")["degree"], kl_q=spec["kl_q"], lam=lam, opt_loss=opt_loss)
    for E in EPOCHS:
        runs = [np.load(o / "runs" / f"E{E}_s{s}" / "summary.npz") for s in SEEDS]
        C = int(runs[0]["chunks_per_epoch"])
        out[f"E{E}_r"] = np.median([z["length"] for z in runs], 0).astype(np.float32)
        out[f"E{E}_par"] = np.median([z["par"] for z in runs], 0).astype(np.float32)
        out[f"E{E}_clock"] = np.median([clock(z["pairs_per_epoch"], E, C) for z in runs], 0).astype(np.float32)
        out[f"E{E}_t"] = np.arange(E * C + 1) / C
        out[f"E{E}_opt_length"] = runs[0]["opt_length"]
        out[f"E{E}_loss"] = np.array([blog.solver_loss(J, Nn, *(np.load(o / "runs" / f"E{E}_s{s}" / f"vec_e{E}.npz")[k].astype(np.float64)
                                                                 for k in "UV"))["loss"] for s in SEEDS])
        print(f"[reduce {setting}] E{E} done, loss gap {np.median(out[f'E{E}_loss']) / opt_loss - 1:.4f}", flush=True)
    np.savez(o / "reduced.npz", **out)


if __name__ == "__main__":
    main(sys.argv[1])
