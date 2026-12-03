"""Training snapshots of BlogCatalog vectors under Gensim defaults, for the slider page.

One fresh-walk run (seed 0, the corpus rule of blog.py's fresh mode) trained in chunks so that the
vectors can be read during training: epoch 1 in 10 chunks, epochs 2-5 in 4 chunks each. Each chunk
calls Gensim's train() with start/end step sizes cut from the full linear schedule 0.025 -> 0.0001,
so the schedule is Gensim's, but Gensim's internal random stream is not that of fresh_s0.npz (the
endpoint is compared with fresh_s* as a check, not expected to match node by node).

At every snapshot: balanced factors of (U, V), rotated onto the objective part's balanced factors
(opt_s0) by orthogonal Procrustes (balanced factors are fixed up to a rotation, so this loses
nothing). Saved per snapshot: all nodes' balanced norms, each node's component along its own optimal
vector and the perpendicular remainder (both relative to the optimal norm), and the 2D coordinates
of a display subset on the optimum's top two singular directions.
Update clock t_i(tau) = updates per epoch (clock_check.npz) x step sizes summed so far.
Inputs:  results/sampled_target/blog/defaults/{setup,opt_s0}.npz, results/sampled_target/blog/clock_check.npz
Output:  results/sampled_target/blog/trajectory.npz
Run: .venv/bin/python -I scripts/sampled_target/trajectory.py [E]
  E epochs instead of 5 (Gensim's decay stretched over E epochs; 20 chunks per epoch, per-node summaries
  every 0.05 epoch, full U and V at the start and every epoch end) -> results/sampled_target/blog/trajectory_E{E}.npz
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blog import R, SETTINGS, gensim_model, graph, keys, out, walks  # noqa: E402

SETTING, SEED, A0, A1, SUBSET_PER_BIN = "defaults", 0, 0.025, 0.0001, 40
CHUNKS = [10, 4, 4, 4, 4]


def balanced_factors(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s)


def main(epochs: int = 5) -> None:
    global CHUNKS
    if epochs != 5:
        CHUNKS = [20] * epochs  # every 0.05 epoch, matching smooth_walk.py's dense record
    o, z = out(SETTING), np.load(out(SETTING) / "setup.npz")
    deg = z["degree"]
    opt = np.load(o / "opt_s0.npz", allow_pickle=True)
    Ustar = balanced_factors(opt["U"], opt["V"])
    nstar = np.linalg.norm(Ustar, axis=1)
    axes = np.linalg.svd(Ustar, full_matrices=False)[2][:2].T
    per_epoch = np.load(o.parent / "clock_check.npz")["defaults_t"] / (SETTINGS[SETTING]["epochs"] * (A0 + A1) / 2)

    rng = np.random.default_rng(1)
    edges = 10 ** np.arange(0, np.log10(deg.max()) + 0.25, 0.25)
    idx = np.digitize(deg, edges)
    subset = np.sort(np.concatenate([rng.choice(np.flatnonzero(idx == b), min(SUBSET_PER_BIN, (idx == b).sum()), replace=False)
                                     for b in np.unique(idx)]))

    A = graph()
    n, K = A.shape[0], keys(A.shape[0])
    m = gensim_model(SETTING, SEED, A, alpha=A0, min_alpha=A1)
    order = np.array([int(k) for k in m.wv.index_to_key])
    total = sum(CHUNKS)
    frac = np.concatenate([[0.0], np.cumsum([1 / (len(CHUNKS) * c) for c in CHUNKS for _ in range(c)])])
    alpha = lambda f: A0 - (A0 - A1) * f  # noqa: E731
    snaps = dict(norm=[], par=[], perp=[], xy=[], sum_alpha=[], progress=[])
    full = dict(U=[], V=[], progress=[])  # full vectors at the start and every epoch end

    def record(f: float, sum_a: float) -> None:
        U, V = np.zeros((n, Ustar.shape[1])), np.zeros((n, Ustar.shape[1]))
        U[order], V[order] = m.wv.vectors, m.syn1neg
        if np.abs(V).max() == 0:
            Ub = np.zeros_like(U)
        else:
            Ub = balanced_factors(U, V)
            p, _, q = np.linalg.svd(Ub.T @ Ustar)
            Ub = Ub @ (p @ q)
        par = (Ub * Ustar).sum(1) / nstar**2
        snaps["norm"].append(np.linalg.norm(Ub, axis=1))
        snaps["par"].append(par)
        snaps["perp"].append(np.linalg.norm(Ub - par[:, None] * Ustar, axis=1) / nstar)
        snaps["xy"].append(Ub[subset] @ axes)
        snaps["sum_alpha"].append(sum_a)
        snaps["progress"].append(f)
        return U, V

    def keep(U: np.ndarray, V: np.ndarray, f: float) -> None:
        full["U"].append(U.astype(np.float32)), full["V"].append(V.astype(np.float32)), full["progress"].append(f)

    t0, k, sum_a = time.perf_counter(), 0, 0.0
    keep(*record(0.0, 0.0), 0.0)
    for epoch, c in enumerate(CHUNKS):
        w = walks(A, np.random.default_rng([SEED, epoch]))
        for part in np.array_split(np.arange(len(w)), c):
            f0, f1 = frac[k], frac[k + 1]
            m.train(K[w[part]].tolist(), total_examples=len(part), epochs=1, start_alpha=alpha(f0), end_alpha=alpha(f1))
            k += 1
            sum_a += (f1 - f0) * len(CHUNKS) * (alpha(f0) + alpha(f1)) / 2
            Ucur, Vcur = record(f1, sum_a)
            print(f"[trajectory] chunk {k}/{total}, {time.perf_counter() - t0:.0f}s", flush=True)
        keep(Ucur, Vcur, f1)
        if epochs != 5 and (epoch + 1) % 2 == 0:  # partial save every 2 epochs, for live viewing
            np.savez(o.parent / f"trajectory_E{epochs}_partial.npz", degree=deg, opt_norm=nstar,
                     **{k_: np.array(v) for k_, v in snaps.items() if k_ != "xy"})
    np.savez(o.parent / ("trajectory.npz" if epochs == 5 else f"trajectory_E{epochs}.npz"), degree=deg, opt_norm=nstar, subset=subset, opt_xy=Ustar[subset] @ axes,
             updates_per_epoch=per_epoch, n_walks_per_epoch=n * R, **{k_: np.array(v) for k_, v in snaps.items()},
             **({f"full_{k_}": np.array(v) for k_, v in full.items()} if epochs != 5 else {}))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
