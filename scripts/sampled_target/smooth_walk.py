"""Smooth walk: Gensim's training at defaults with every noisy update replaced by its exact average.

Question: at Gensim defaults on BlogCatalog, rare nodes end far short of their optimal norm (0.66 at
degree 1), and fresh-walk runs show the same shortfall. Is that shortfall present without sampling
noise, i.e. is it too little optimization rather than noise?

Smooth walker: start from Gensim's own initial vectors (seed 0: centre vectors from Gensim's
initializer, context vectors zero), then follow Gensim's average update over one corpus,
    S_ij = [|x_ij| < 6] (J_ij (1 - s~(x_ij)) - N_ij s~(x_ij)),  dU = a S V,  dV = a S^T U
(s~ = Gensim's 1000-bin sigmoid table indexed int((x + 6) * 83), x in float32; the update of
t1_gradient.py.formula, which passed R1 at the optimum). Each epoch is K equal sub-steps; the step
size a follows Gensim's linear decay 0.025 -> 0.0001 over 5 epochs, evaluated at each sub-step's
midpoint. J, N are the expected counts per corpus that the optimum (opt_s0) was computed from.

Pass rule (written 2026-12-02, before running):
  Converged: doubling K changes no degree-bin median of norm/optimal norm by more than 0.005
    (bins: 4 per decade of degree, >= 10 nodes).
  Then, in every degree bin, compare the final balanced norm / optimal norm with the mean of the 5
  fresh-walk Gensim runs (fresh_s*.npz):
    A "too little optimization": within 0.05 of Gensim in every bin.
    B "noise": within 0.05 of 1 (the optimum) in every bin.
    Otherwise: report the fraction of Gensim's shortfall the smooth walker closes, per bin.
  Reported, not tested: the time course against trajectory.npz, the part off each node's optimal
  vector, and the expected loss against Gensim's runs.

Stages:
  init                 .venv   Gensim's seed-0 initial vectors -> defaults/smooth/init.npz
  run K [E]            torch   smooth walk, K sub-steps per epoch -> defaults/smooth/walk_K{K}.npz
                               (E epochs instead of 5: Gensim's decay stretched over E epochs, snapshots
                               every 0.1 epoch in epoch 1 and every epoch after -> walk_E{E}_K{K}.npz)
                               (full U, V at the 27 replay points, expected loss at each)
  report               numpy   convergence, comparison, pass rule -> defaults/smooth/report.json
Run: init locally; target + run on a GPU server (CUDA_VISIBLE_DEVICES picks the GPU), report anywhere.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402

SETTING, A0, A1, EPOCHS = "defaults", 0.025, 0.0001, 5
CHUNKS = [10, 4, 4, 4, 4]  # replay snapshot points per epoch, as trajectory.py
DENSE_PER_EPOCH = 20  # dense per-node record (norm, along/off parts, loss) every 1/20 epoch
PARTIAL_EVERY = 2  # epochs between partial saves of the dense record (long runs only)
OUT = blog.out(SETTING) / "smooth"


def snapshot_steps(K: int) -> list[int]:
    steps = [0]
    for e, c in enumerate(CHUNKS):
        assert K % c == 0, f"K must be divisible by {c}"
        steps += [e * K + K // c * (j + 1) for j in range(c)]
    return steps


def stage_init() -> None:
    A = blog.graph()
    m = blog.gensim_model(SETTING, 0, A, alpha=A0, min_alpha=A1)
    order = np.array([int(k) for k in m.wv.index_to_key])
    U, V = np.zeros(m.wv.vectors.shape), np.zeros(m.wv.vectors.shape)
    U[order], V[order] = m.wv.vectors, m.syn1neg
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "init.npz", U=U, V=V)
    print(f"[init] U norm mean {np.linalg.norm(U, axis=1).mean():.4f}, V max {np.abs(V).max()}")


def stage_run(K: int) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    J, Nn = blog.load_target(SETTING)
    Jt, Nt = torch.tensor(J, dtype=torch.float32, device=dev), torch.tensor(Nn, dtype=torch.float32, device=dev)
    del J, Nn
    z = np.load(OUT / "init.npz")
    U = torch.tensor(z["U"], dtype=torch.float32, device=dev)
    V = torch.tensor(z["V"], dtype=torch.float32, device=dev)
    tab = torch.sigmoid((torch.arange(1000, dtype=torch.float64) / 1000 * 2 - 1) * 6).float().to(dev)

    def loss() -> float:  # E[L] as the solver minimizes it (blog.stage_optimum, unclamped)
        xt = blog.A_EFF * (U @ V.T).double() + blog.B_EFF
        return float(-(Jt.double() * torch.nn.functional.logsigmoid(xt) + Nt.double() * torch.nn.functional.logsigmoid(-xt)).sum())

    snaps = snapshot_steps(K)
    rec = dict(U=[], V=[], loss=[], step=[], progress=[], sum_alpha=[])
    # dense per-node record (every 0.05 epoch) for continuous sliders: balanced norm, part along the
    # node's optimal vector and part pointing elsewhere (both / optimal norm), and the expected loss
    dense = K // DENSE_PER_EPOCH
    opt = np.load(blog.out(SETTING) / "opt_s0.npz", allow_pickle=True)
    Us = torch.tensor(balanced_factors(opt["U"], opt["V"]), device=dev)
    ns = torch.linalg.norm(Us, dim=1)
    lite = dict(norm=[], par=[], perp=[], loss=[], step=[], progress=[], sum_alpha=[])

    def record_lite(step: int, sum_a: float) -> None:
        U64, V64 = U.double(), V.double()
        if float(V64.abs().max()) == 0:
            z0 = np.zeros(len(U64), dtype=np.float32)
            nb, par, perp = z0, z0, z0
        else:
            qu, ru = torch.linalg.qr(U64)
            _, rv = torch.linalg.qr(V64)
            a, s, _ = torch.linalg.svd(ru @ rv.T)
            Ub = qu @ a * s.sqrt()
            p, _, q = torch.linalg.svd(Ub.T @ Us)
            Ub = Ub @ (p @ q)
            pr = (Ub * Us).sum(1) / ns**2
            nb = (torch.linalg.norm(Ub, dim=1) / ns).float().cpu().numpy()
            par = pr.float().cpu().numpy()
            perp = (torch.linalg.norm(Ub - pr[:, None] * Us, dim=1) / ns).float().cpu().numpy()
        for k_, v_ in (("norm", nb), ("par", par), ("perp", perp), ("loss", loss()), ("step", step),
                       ("progress", step / (EPOCHS * K)), ("sum_alpha", sum_a)):
            lite[k_].append(v_)

    def record(step: int, sum_a: float) -> None:
        rec["U"].append(U.cpu().numpy()), rec["V"].append(V.cpu().numpy())
        rec["loss"].append(loss()), rec["step"].append(step)
        rec["progress"].append(step / (EPOCHS * K)), rec["sum_alpha"].append(sum_a)

    t0, sum_a = time.perf_counter(), 0.0
    record(0, 0.0)
    record_lite(0, 0.0)
    total = EPOCHS * K
    for step in range(total):
        a = A0 - (A0 - A1) * (step + 0.5) / total
        x = U @ V.T
        st = tab[((x + 6) * 83).long().clamp(0, 999)]
        S = torch.where(x.abs() < 6, Jt * (1 - st) - Nt * st, 0)
        dU, dV = S @ V, S.T @ U
        U += (a / K) * dU
        V += (a / K) * dV
        sum_a += a / K
        if (step + 1) % dense == 0:
            record_lite(step + 1, sum_a)
        if EPOCHS != 5 and (step + 1) % (PARTIAL_EVERY * K) == 0:  # partial dense record, for live viewing
            np.savez(OUT / f"walk_E{EPOCHS}_K{K}_partial.npz", **{f"dense_{k}": np.array(v) for k, v in lite.items()})
        if step + 1 in snaps:
            if not torch.isfinite(U).all():
                raise SystemExit(f"[run K={K}] non-finite vectors at step {step + 1}")
            record(step + 1, sum_a)
            print(f"[run K={K}] step {step + 1}/{total}, epoch {(step + 1) / K:.2f}, loss {rec['loss'][-1]:.6g}, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / (f"walk_K{K}.npz" if EPOCHS == 5 else f"walk_E{EPOCHS}_K{K}.npz"), K=K, seconds=time.perf_counter() - t0,
                        **{k: np.array(v) for k, v in rec.items()}, **{f"dense_{k}": np.array(v) for k, v in lite.items()})


def balanced_factors(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s)


def stage_report() -> None:
    o, z = blog.out(SETTING), np.load(blog.out(SETTING) / "setup.npz")
    deg = z["degree"]
    opt = np.load(o / "opt_s0.npz", allow_pickle=True)
    Ustar = balanced_factors(opt["U"], opt["V"])
    nstar = np.linalg.norm(Ustar, axis=1)
    x, _, keep, idx = blog.bin_means(deg, nstar)
    bmed = lambda y: np.array([np.median(y[idx == b]) for b in keep])  # noqa: E731

    def split(U, V):
        if np.abs(V).max() == 0:
            return np.zeros(len(U)), np.zeros(len(U)), np.zeros(len(U))
        Ub = balanced_factors(U, V)
        p, _, q = np.linalg.svd(Ub.T @ Ustar)
        Ub = Ub @ (p @ q)
        par = (Ub * Ustar).sum(1) / nstar**2
        return np.linalg.norm(Ub, axis=1) / nstar, par, np.linalg.norm(Ub - par[:, None] * Ustar, axis=1) / nstar

    fresh = np.mean([split(*(np.load(f, allow_pickle=True)[k] for k in "UV"))[0] for f in sorted(o.glob("fresh_s*.npz"))], 0)
    g = bmed(fresh)
    res = dict(bin_degree=x.round(2).tolist(), bin_n=[int((idx == b).sum()) for b in keep],
               gensim_fresh=g.round(4).tolist(), walks={})
    series = {}
    for f in sorted(OUT.glob("walk_K*.npz"), key=lambda p: int(p.stem[6:])):
        w = np.load(f)
        K = int(w["K"])
        parts = [split(w["U"][s], w["V"][s]) for s in range(len(w["step"]))]
        ratio, par, perp = (np.array([p[i] for p in parts]) for i in range(3))
        series[K] = dict(ratio=ratio, par=par, perp=perp, loss=w["loss"], progress=w["progress"], sum_alpha=w["sum_alpha"])
        fin = bmed(ratio[-1])
        res["walks"][K] = dict(seconds=float(w["seconds"]), final_ratio=fin.round(4).tolist(),
                               final_par=bmed(par[-1]).round(4).tolist(), final_perp=bmed(perp[-1]).round(4).tolist(),
                               final_loss=float(w["loss"][-1]))
    Ks = sorted(series)
    conv = [float(np.abs(bmed(series[b]["ratio"][-1]) - bmed(series[a]["ratio"][-1])).max()) for a, b in zip(Ks[:-1], Ks[1:])]
    res["convergence"] = dict(K=Ks, max_bin_change_on_doubling=conv, passed=bool(conv and conv[-1] <= 0.005))
    best = bmed(series[Ks[-1]]["ratio"][-1])
    res["verdict"] = dict(K=Ks[-1], max_gap_to_gensim=float(np.abs(best - g).max()), max_gap_to_optimum=float(np.abs(best - 1).max()),
                          A_too_little_optimization=bool(np.abs(best - g).max() <= 0.05),
                          B_noise=bool(np.abs(best - 1).max() <= 0.05),
                          fraction_of_gensim_shortfall_closed=[round(float((b - gg) / (1 - gg)), 3) if 1 - gg > 0.02 else None
                                                               for b, gg in zip(best, g)])
    res["expected_loss"] = dict(optimum=None, smooth_final=res["walks"][Ks[-1]]["final_loss"])
    (OUT / "report.json").write_text(json.dumps(res, indent=1))
    np.savez(OUT / "report_series.npz", degree=deg, opt_norm=nstar, fresh_ratio=fresh,
             **{f"K{K}_{k}": v for K, d in series.items() for k, v in d.items()})
    print(json.dumps({k: v for k, v in res.items() if k != "walks"}, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "init":
        stage_init()
    elif stage == "run":
        if len(sys.argv) > 3 and int(sys.argv[3]) != EPOCHS:
            EPOCHS = int(sys.argv[3])
            CHUNKS = [10] + [1] * (EPOCHS - 1)
        stage_run(int(sys.argv[2]))
    elif stage == "report":
        stage_report()
