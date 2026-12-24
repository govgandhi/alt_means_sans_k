"""One Gensim training run for the overnight clock and model-graph tests (analysis/overnight_spec.md).

Gensim at setting SETTING (blog.SETTINGS) on the graph given by BLOG_GRAPH / BLOG_OUT (BlogCatalog when
unset), fresh walks every epoch (rule of blog.py's fresh mode), starting step 0.025 with Gensim's linear decay
to 0.0001 over E epochs, seed SEED. Each epoch is trained in C = ceil(100 / E) chunks so that per-node
summaries exist at about 100 points.

Waits until the optimum for (graph, SETTING) is accepted (OUT/SETTING/accepted.flag, written by accept.py);
exits without training if it is rejected, or, for a fallback window (--fallback-for W), if window W was
accepted instead. With --train-rejected it also trains when the optimum is rejected (owner, 2026-12-22: Fig. 2(c)
draws networks with rejected optima dashed, so their runs must exist); the summary is then against start 0 of
a rejected optimum, and status.json records optimum_rejected.

Records (OUT/SETTING/runs/E{E}_s{SEED}/):
  summary.npz  per-node balanced length / optimal length, part along the optimal vector, part pointing
               elsewhere (both / optimal length), at every chunk end; step-size sum and progress at each point;
               per-node pair counts per epoch (pairs that update each node's vector, simulated from that epoch's
               walks with Gensim's subsampling and shrinking window rules; Gensim's own draws are not exposed)
  vec_e{k}.npz full centre and context vectors (float32, node order) at the start (k = 0) and each epoch end
  status.json  phase, % done, elapsed, time left (from this run's own pace), updated after every chunk
Partial: summary.npz is rewritten after every epoch.
Run: BLOG_OUT=... BLOG_GRAPH=... python -I scripts/overnight/train_run.py SETTING E SEED [--fallback-for W] [--train-rejected]
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampled_target"))
import blog  # noqa: E402

A0, A1 = 0.025, 0.0001


def balanced_factors(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s)


def pair_counts(w: np.ndarray, kappa: np.ndarray, window: int, shrink: bool, rng: np.random.Generator, n: int) -> np.ndarray:
    keep = rng.random(w.shape) < kappa[w]
    order = np.argsort(~keep, axis=1, kind="stable")
    tok = np.where(np.take_along_axis(keep, order, 1), np.take_along_axis(w, order, 1), -1)
    b = window - rng.integers(0, window, tok.shape) if shrink else np.full(tok.shape, window)
    counts = np.zeros(n)
    for o in range(1, window + 1):
        ok = (tok[:, :-o] >= 0) & (tok[:, o:] >= 0)
        counts += np.bincount(tok[:, o:][ok & (b[:, :-o] >= o)], minlength=n)
        counts += np.bincount(tok[:, :-o][ok & (b[:, o:] >= o)], minlength=n)
    return counts


def write_status(path: Path, **kw) -> None:
    path.write_text(json.dumps(dict(updated=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)))


def main(setting: str, E: int, seed: int, fallback_for: str | None, train_rejected: bool = False) -> None:
    o = blog.out(setting)
    assert seed == blog.SEED, f"seed {seed} must match BLOG_SEED {blog.SEED} (its tables and optimum live in seed{blog.SEED}/)"
    run = o / "runs" / f"E{E}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    status = run / "status.json"
    t_wait = time.time()
    rejected = train_rejected and (o / "rejected.flag").exists()
    while not (o / "accepted.flag").exists() and not rejected:
        if (o / "rejected.flag").exists() or (fallback_for and (blog.out(fallback_for) / "accepted.flag").exists()):
            write_status(status, phase="skipped", reason="optimum rejected or fallback not needed")
            return
        write_status(status, phase="waiting for optimum", waited_s=round(time.time() - t_wait))
        time.sleep(30)
    blog.blas_ok()
    A = blog.graph()
    n, cfg = A.shape[0], blog.SETTINGS[setting]
    K = blog.keys(n)
    kappa = np.load(o / "setup.npz")["kappa"]
    opt = np.load(o / "opt_s0.npz", allow_pickle=True)
    Ustar = balanced_factors(opt["U"], opt["V"])
    nstar = np.linalg.norm(Ustar, axis=1)
    live = nstar > 0
    m = blog.gensim_model(setting, seed, A, alpha=A0, min_alpha=A1)
    order = np.array([int(k) for k in m.wv.index_to_key])
    C = math.ceil(100 / E)
    total = E * C
    rec = dict(length=[], par=[], perp=[], progress=[], sum_alpha=[])
    pairs = []

    def vectors() -> tuple[np.ndarray, np.ndarray]:
        U, V = np.zeros((n, cfg["vector_size"]), np.float32), np.zeros((n, cfg["vector_size"]), np.float32)
        U[order], V[order] = m.wv.vectors, m.syn1neg
        return U, V

    def record(f: float, sa: float) -> None:
        U, V = vectors()
        if np.abs(V).max() == 0:
            z = np.zeros(n)
            L, par, perp = z, z, z
        else:
            Ub = balanced_factors(U.astype(np.float64), V.astype(np.float64))
            p, _, q = np.linalg.svd(Ub[live].T @ Ustar[live])
            Ub = Ub @ (p @ q)
            ns = np.where(live, nstar, 1.0)
            par = (Ub * Ustar).sum(1) / ns**2
            L = np.linalg.norm(Ub, axis=1) / ns
            perp = np.linalg.norm(Ub - par[:, None] * Ustar, axis=1) / ns
        for k, v in (("length", L), ("par", par), ("perp", perp), ("progress", f), ("sum_alpha", sa)):
            rec[k].append(np.asarray(v, dtype=np.float32) if np.ndim(v) else v)

    def save_summary() -> None:
        np.savez(run / "summary.npz", degree=np.asarray(A.sum(1)).ravel(), opt_length=nstar, live=live,
                 pairs_per_epoch=np.array(pairs), setting=setting, E=E, seed=seed, chunks_per_epoch=C,
                 **{k: np.array(v) for k, v in rec.items()})

    alpha = lambda f: A0 - (A0 - A1) * f  # noqa: E731
    t0, k, sa = time.time(), 0, 0.0
    record(0.0, 0.0)
    np.savez(run / "vec_e0.npz", **dict(zip("UV", vectors())))
    for e in range(E):
        w = blog.walks(A, np.random.default_rng([seed, e]))
        pairs.append(pair_counts(w, kappa, cfg["window"], cfg["shrink_windows"], np.random.default_rng([seed, e, 7]), n).astype(np.float32))
        for part in np.array_split(np.arange(len(w)), C):
            f0, f1 = k / total, (k + 1) / total
            m.train(K[w[part]].tolist(), total_examples=len(part), epochs=1, start_alpha=alpha(f0), end_alpha=alpha(f1))
            k += 1
            sa += (f1 - f0) * E * (alpha(f0) + alpha(f1)) / 2
            record(f1, sa)
            el = time.time() - t0
            write_status(status, phase="training", done_pct=round(100 * k / total, 1), elapsed_s=round(el),
                         left_s=round(el / k * (total - k)), epoch=round(k / C, 2), of_epochs=E)
        np.savez(run / f"vec_e{e + 1}.npz", **dict(zip("UV", vectors())))
        save_summary()
    write_status(status, phase="done", done_pct=100.0, elapsed_s=round(time.time() - t0), left_s=0, optimum_rejected=rejected)


if __name__ == "__main__":
    a = sys.argv[1:]
    fb = a[a.index("--fallback-for") + 1] if "--fallback-for" in a else None
    try:
        main(a[0], int(a[1]), int(a[2]), fb, "--train-rejected" in a)
    except Exception as exc:  # recorded so the status table shows failures
        o = blog.out(a[0]) / "runs" / f"E{a[1]}_s{a[2]}"
        o.mkdir(parents=True, exist_ok=True)
        write_status(o / "status.json", phase="failed", error=repr(exc)[:300])
        raise
