"""BlogCatalog at the three Fig. 1 settings: objective part (exact expected-loss minimum) vs Gensim.

Graph: BlogCatalog (data/external/blogcatalog/downloads/blogcatalog.mat, fetch_data.py), symmetrized,
no self-loops: 10,312 nodes, one component. Walks: 10 per node, 80 tokens, uniform starts.
Settings (scripts/step0/train.py COLUMNS A, B, SW): see SETTINGS below. Target and solver as in
target.py and step1.py (effective sigmoid 0.996 x - 0.030); nodes dropped by min_count have
kappa = q = 0, so they are absent from the target and from every comparison.

Gensim's tables (q, kappa) come from the corpus a run trains on (owner, 2026-12-10; walk_starts_uniform_spec.md
Part 3): for seed S, the walks drawn with rng [S, 0], which is the reused corpus of `train normal` and epoch 0 of
`train fresh` and of overnight/train_run.py. Each seed therefore has its own target and optimum. The seed is set by
env BLOG_SEED (default 0); every stage reads and writes results/sampled_target/blog/SETTING/seedS/.

Stages (outputs in results/sampled_target/blog/SETTING/seedS/):
  setup SETTING                .venv      Gensim vocab -> q, kappa, degree           setup.npz
  target SETTING               .venv-toy  exact J, N on the GPU                       target.npy
  optimum SETTING S            .venv-toy  minimum of the expected loss, start S       opt_sS.npz
  train SETTING MODE S         .venv      Gensim, MODE = normal | fresh, seed S       MODE_sS.npz
  losscheck SETTING W K        .venv      frozen vectors, Gensim's own loss at step
                                          size 0, corpora W, W+K, ... of 50 per set   losscheck_wW.npz
  eval SETTING                 .venv-toy  checks, per-node figure                     eval.json, SETTING.png
  summary                      .venv-toy  Fig. 1(c)-style panel per setting           summary.png
Solver stop: float32 stage, then float64 until no degree-bin median moves by > 1e-5 for 3
consecutive L-BFGS rounds (the BA runs settled there; later rounds moved medians < 1e-5).
Run: scripts/sampled_target/run_blog.sh (on a GPU server); watch: scripts/sampled_target/track_blog.sh
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from target import expected_counts_torch, gensim_tables  # noqa: E402

R, L, NEG = 10, 80, 5
A_EFF, B_EFF = 83 * 0.012, 83 * 0.012 * 6 - 6 - 0.006
SETTINGS = {
    "defaults": dict(vector_size=100, window=5, shrink_windows=True, ns_exponent=0.75, sample=1e-3, min_count=5, epochs=5),
    # sampled BA of main.tex Sec. II (step1.py's Stage 0 setting), run through this pipeline since 2026-12-10
    "stage0": dict(vector_size=100, window=5, shrink_windows=False, ns_exponent=1.0, sample=0.0, min_count=1, epochs=5),
    "murray": dict(vector_size=300, window=1, shrink_windows=False, ns_exponent=1.0, sample=0.0, min_count=50, epochs=5),
    "sw": dict(vector_size=100, window=10, shrink_windows=True, ns_exponent=0.75, sample=1e-4, min_count=1, epochs=20),
    # loss-check diagnostics only: defaults with one ingredient removed
    "d_noshrink": dict(vector_size=100, window=5, shrink_windows=False, ns_exponent=0.75, sample=1e-3, min_count=5, epochs=5),
    "d_nosample": dict(vector_size=100, window=5, shrink_windows=True, ns_exponent=0.75, sample=0.0, min_count=5, epochs=5),
    # specificity check (spec_check.py): defaults with negatives drawn in proportion to frequency (exponent 1)
    "d_exp1": dict(vector_size=100, window=5, shrink_windows=True, ns_exponent=1.0, sample=1e-3, min_count=5, epochs=5),
    # clock test (analysis/overnight_spec.md): defaults with only the window changed
    **{f"w{w}": dict(vector_size=100, window=w, shrink_windows=True, ns_exponent=0.75, sample=1e-3, min_count=5, epochs=5)
       for w in (3, 4, 7, 10)},
    # block-model dimension check (scripts/paper_figs/run_sbm_dims.sh): defaults with only the dimension changed
    **{f"d{d}": dict(vector_size=d, window=5, shrink_windows=True, ns_exponent=0.75, sample=1e-3, min_count=5, epochs=5)
       for d in (3, 10, 30)},
}
# Window 1 on BlogCatalog: 99.25% of node pairs never co-occur (J = 0) and carry 79% of the negative
# weight; their free optimal score is -infinity, so without Gensim's +-6 update cut-off the objective
# has no finite minimum. Gensim never moves a score past +-6, so for this setting the objective part
# is computed with scores clamped to [-6, 6] (zero gradient outside: Gensim's average update exactly).
# One unclamped start ("free" diagnostic, file freediag_s0.npz) shows the divergence directly.
CLAMP6 = {"murray"}
LABELS = {"defaults": "Gensim defaults", "murray": "Murray et al. (PNAS)", "sw": "Schakel & Wilson"}
N_CHECK = 50  # fresh corpora per frozen vector set in the loss check
# Gensim sums its loss in float32; it is reset and read every LC_BATCH walks (env BLOG_LC_BATCH)
LC_BATCH = int(os.environ.get("BLOG_LC_BATCH", "25"))


# Link prediction (linkpred.py) reuses every stage on a training graph: BLOG_GRAPH = scipy .npz of its
# adjacency, BLOG_OUT = output root. Unset, the stages run on full BlogCatalog as before.
GRAPH_FILE, OUT_ROOT = os.environ.get("BLOG_GRAPH"), Path(os.environ.get("BLOG_OUT", ROOT / "results/sampled_target/blog"))
SEED = int(os.environ.get("BLOG_SEED", "0"))  # the training seed whose corpus gives Gensim's tables


def out(setting: str) -> Path:
    p = OUT_ROOT / setting / f"seed{SEED}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def graph() -> sp.csr_array:
    import scipy.io

    if GRAPH_FILE:
        return sp.csr_array(sp.load_npz(GRAPH_FILE)).astype(np.float64)
    A = sp.csr_array(scipy.io.loadmat(ROOT / "data/external/blogcatalog/downloads/blogcatalog.mat")["network"])
    A = sp.csr_array(((A + A.T) > 0).astype(np.float64))
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def walks(A: sp.csr_array, rng: np.random.Generator) -> np.ndarray:
    n = A.shape[0]
    indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    w = np.empty((n * R, L), dtype=np.int64)
    w[:, 0] = np.repeat(np.arange(n), R)
    for t in range(1, L):
        cur = w[:, t - 1]
        deg = indptr[cur + 1] - indptr[cur]
        w[:, t] = indices[indptr[cur] + (rng.random(len(cur)) * deg).astype(np.int64)]
    return w


def keys(n: int) -> np.ndarray:
    return np.array([str(i) for i in range(n)], dtype=object)


def gensim_model(setting: str, seed: int, A: sp.csr_array, **extra):
    from gensim.models import Word2Vec

    cfg = SETTINGS[setting]
    m = Word2Vec(sg=1, hs=0, negative=NEG, workers=1, seed=seed, **cfg, **extra)
    m.build_vocab(keys(A.shape[0])[walks(A, np.random.default_rng([seed, 0]))].tolist())  # the seed's own corpus
    return m


def blas_ok() -> float:
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_control_gensim import blas_check

    # exact equality fails on ember (a uniform 7e-7 relative bias, every OpenBLAS kernel); accepted
    # 2026-12-01 as far below Gensim's sigmoid-table step (0.012) and its 0.4% table quirk
    err = max(abs(v / float(k) - 1) for k, v in blas_check(strict=False)["dot_products"].items() if float(k))
    assert err < 1e-6, f"Gensim BLAS dot product off by {err:.1e} relative"
    return err


def log_bins(deg: np.ndarray) -> np.ndarray:
    """Log-spaced degree bins, 4 per factor of 10 (Fig. 1's binning)."""
    return 10 ** np.arange(np.floor(np.log10(deg.min()) * 4) / 4, np.log10(deg.max()) + 0.25, 0.25)


def bin_means(deg: np.ndarray, y: np.ndarray, min_nodes: int = 10):
    e = log_bins(deg)
    idx = np.digitize(deg, e)
    keep = [b for b in np.unique(idx) if (idx == b).sum() >= min_nodes]
    return (np.array([np.exp(np.log(deg[idx == b]).mean()) for b in keep]),
            np.array([y[idx == b].mean() for b in keep]), keep, idx)


def balanced(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def stage_setup(setting: str) -> None:
    A = graph()
    m = gensim_model(setting, SEED, A)
    q, kappa = gensim_tables(m, A.shape[0])
    np.savez(out(setting) / "setup.npz", degree=np.asarray(A.sum(1)).ravel(), q=q, kappa=kappa)
    print(f"[setup {setting}] {A.shape[0]} nodes, {int((kappa == 0).sum())} dropped by min_count, "
          f"{int(((kappa > 0) & (kappa < 1)).sum())} subsampled (min keep {kappa[kappa > 0].min():.3f})", flush=True)


def load_target(setting: str) -> tuple[np.ndarray, np.ndarray]:
    JN = np.load(out(setting) / "target.npy", mmap_mode="r")
    return np.array(JN[0]), np.array(JN[1])


def stage_target(setting: str) -> None:
    import torch

    t0 = time.perf_counter()
    z = np.load(out(setting) / "setup.npz")
    cfg = SETTINGS[setting]
    J, Nn = expected_counts_torch(graph(), z["q"], z["kappa"], R, L, cfg["window"], NEG, cfg["shrink_windows"],
                                  device="cuda" if torch.cuda.is_available() else "cpu")
    np.save(out(setting) / "target.npy", np.stack([J, Nn]))
    # structured frozen vectors for the loss check: rank-20 balanced factors of the full-rank target
    live = z["kappa"] > 0
    X = np.zeros_like(J)
    with np.errstate(divide="ignore"):
        X[np.ix_(live, live)] = np.clip(((np.log(J) - np.log(Nn) - B_EFF) / A_EFF)[np.ix_(live, live)], -5, 5)
    u, s, v = torch.svd_lowrank(torch.tensor(X, device="cuda" if torch.cuda.is_available() else "cpu"), q=20)
    U, V = (u * s.sqrt()).cpu().numpy(), (v * s.sqrt()).cpu().numpy()
    np.savez(out(setting) / "check_vectors.npz", U_svd=U, V_svd=V)
    print(f"[target {setting}] {time.perf_counter() - t0:.0f}s, positive pairs per corpus {J.sum():.4g}", flush=True)


def stage_optimum(setting: str, start: int, free: bool = False) -> None:
    import torch

    t0 = time.perf_counter()
    o, z = out(setting), np.load(out(setting) / "setup.npz")
    deg, live = z["degree"], z["kappa"] > 0
    J, Nn = load_target(setting)
    n, d = J.shape[0], SETTINGS[setting]["vector_size"]
    e = log_bins(deg[live])
    idx = np.digitize(deg[live], e)
    groups = [np.flatnonzero(live)[idx == b] for b in np.unique(idx) if (idx == b).sum() >= 10]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # rebalance needs float64 (not on MPS)
    scale = float(J.sum() + Nn.sum())
    Jt = torch.tensor(J / scale, dtype=torch.float32, device=dev)
    Nt = torch.tensor(Nn / scale, dtype=torch.float32, device=dev)
    del J, Nn
    g = torch.Generator().manual_seed(start)
    U = (0.1 * torch.randn(n, d, generator=g)).to(dev).requires_grad_()
    V = (0.1 * torch.randn(n, d, generator=g)).to(dev).requires_grad_()
    lsig = torch.nn.functional.logsigmoid

    clamp = setting in CLAMP6 and not free
    zero = Jt == 0

    # BLOG_CHUNK = rows per block: the same loss and gradient computed block by block, so no n x n
    # temporary is stored (for graphs whose float64 stage does not fit in GPU memory); unclamped only
    chunk = int(os.environ.get("BLOG_CHUNK", "0"))
    assert not (chunk and clamp), "BLOG_CHUNK does not implement the clamp"

    class BlockLoss(torch.autograd.Function):
        @staticmethod
        def forward(ctx, U_, V_):
            ctx.save_for_backward(U_, V_)
            tot = torch.zeros((), dtype=U_.dtype, device=U_.device)
            for i in range(0, n, chunk):
                x = A_EFF * (U_[i:i + chunk] @ V_.T) + B_EFF
                tot -= (Jt[i:i + chunk] * lsig(x) + Nt[i:i + chunk] * lsig(-x)).sum()
            return tot

        @staticmethod
        def backward(ctx, go):
            U_, V_ = ctx.saved_tensors
            gU, gV = torch.empty_like(U_), torch.zeros_like(V_)
            for i in range(0, n, chunk):
                x = A_EFF * (U_[i:i + chunk] @ V_.T) + B_EFF
                G = A_EFF * (Nt[i:i + chunk] * torch.sigmoid(x) - Jt[i:i + chunk] * torch.sigmoid(-x))
                gU[i:i + chunk] = G @ V_
                gV += G.T @ U_[i:i + chunk]
            return go * gU, go * gV

    def lossf():
        if chunk:
            return BlockLoss.apply(U, V)
        x = U @ V.T
        if clamp:
            x = x.clamp(-6, 6)
        x = A_EFF * x + B_EFF
        return -(Jt * lsig(x) + Nt * lsig(-x)).sum()

    def diagnostics() -> str:
        with torch.no_grad():
            x = U @ V.T
            pushed = float(Nt[zero & (x > -6)].sum() / Nt[zero].sum()) if bool(zero.any()) else 0.0
            return f"mean norm {float(U.norm(dim=1)[torch.tensor(live, device=dev)].mean()):.4f}  never-co-occurring weight above -6 {pushed:.3f}"

    def rebalance():
        qu, ru = torch.linalg.qr(U.detach().double())
        qv, rv = torch.linalg.qr(V.detach().double())
        a, s, bt = torch.linalg.svd(ru @ rv.T)
        U.data = (qu @ a * s.sqrt()).to(U.dtype)
        V.data = (qv @ bt.T * s.sqrt()).to(V.dtype)
        nrm = U.data.norm(dim=1).cpu().numpy()
        return np.array([np.median(nrm[gi]) for gi in groups])

    hist = []
    adam = torch.optim.Adam([U, V], lr=0.02)
    for it in range(1500):
        adam.zero_grad()
        loss = lossf()
        loss.backward()
        adam.step()
    print(f"[opt {setting} s{start}] adam done  loss {loss.item():.9f}  {time.perf_counter() - t0:.0f}s", flush=True)

    def rounds(tag, max_rounds, stop):
        prev, calm = None, 0
        for r in range(max_rounds):
            rebalance()
            opt = torch.optim.LBFGS([U, V], lr=1, max_iter=100, history_size=50, tolerance_grad=0,
                                    tolerance_change=0, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                ls = lossf()
                ls.backward()
                return ls

            opt.step(closure)
            cur = float(closure().detach())
            med = rebalance()
            dmed = float(np.abs(med / prev - 1).max()) if prev is not None else np.inf
            calm = calm + 1 if dmed < stop else 0
            hist.append((tag, r, cur, dmed))
            print(f"[opt {setting} s{start}{' free' if free else ''}] {tag} round {r:3d}  loss {cur:.12f}  "
                  f"max bin-median move {dmed:.1e}  {diagnostics()}  {time.perf_counter() - t0:.0f}s", flush=True)
            if calm >= 3:
                break
            prev = med

    rounds("f32", 40 if not free else 20, 1e-4)
    if dev.type == "cuda" or os.environ.get("BLOG_F64") == "1":  # BLOG_F64=1: float64 stage on CPU too (small graphs)
        Jt, Nt = Jt.double(), Nt.double()
        U = U.detach().double().requires_grad_()
        V = V.detach().double().requires_grad_()
        rounds("f64", 300 if not free else 60, 1e-5)
    rebalance()
    np.savez(o / (f"freediag_s{start}.npz" if free else f"opt_s{start}.npz"), U=U.detach().cpu().double().numpy(), V=V.detach().cpu().double().numpy(),
             hist=np.array(hist, dtype=object), solve_s=time.perf_counter() - t0)
    print(f"[opt {setting} s{start}] done in {time.perf_counter() - t0:.0f}s", flush=True)


def stage_train(setting: str, mode: str, seed: int) -> None:
    assert seed == SEED, f"train seed {seed} must match BLOG_SEED {SEED} (its tables and optimum live in seed{SEED}/)"
    err = blas_ok()
    A = graph()
    n, cfg = A.shape[0], SETTINGS[setting]
    K = keys(n)

    class Fresh:
        def __init__(self):
            self.epoch = 0

        def __iter__(self):
            rng = np.random.default_rng([seed, self.epoch])
            self.epoch += 1
            yield from K[walks(A, rng)].tolist()

    corpus = Fresh() if mode == "fresh" else K[walks(A, np.random.default_rng([seed, 0]))].tolist()
    m = gensim_model(setting, seed, A, alpha=0.025, min_alpha=0.0001)
    t0 = time.perf_counter()
    m.train(corpus, total_examples=n * R, epochs=cfg["epochs"])
    U, V = np.zeros((n, cfg["vector_size"])), np.zeros((n, cfg["vector_size"]))
    for key, i in m.wv.key_to_index.items():
        U[int(key)], V[int(key)] = m.wv.vectors[i], m.syn1neg[i]
    np.savez(out(setting) / f"{mode}_s{seed}.npz", U=U, V=V, train_s=time.perf_counter() - t0)
    print(f"[train {setting} {mode} s{seed}] {time.perf_counter() - t0:.0f}s, BLAS err {err:.1e}", flush=True)


def check_sets(setting: str, n: int) -> dict:
    """Frozen vector sets for the loss check. 'svd' has scores near +-6, where Gensim's skip rule
    flips on single-precision rounding; 'svd_small' is the same vectors scaled so every score has
    |x| <= 5, which tests the formula away from that boundary."""
    z = np.load(out(setting) / "check_vectors.npz")
    rng = np.random.default_rng(7)
    U, V = z["U_svd"], z["V_svd"]
    c = np.sqrt(5.0 / max(float(np.abs(U[i:i + 2000] @ V.T).max()) for i in range(0, n, 2000)))
    return {"random": (rng.normal(0, 20**-0.25, (n, 20)), rng.normal(0, 20**-0.25, (n, 20))),
            "svd": (U, V), "svd_small": (c * U, c * V)}


def stage_losscheck(setting: str, worker: int, workers: int, only: str | None = None) -> None:
    from gensim.models.word2vec_inner import train_batch_sg

    blas_ok()
    A = graph()
    n, cfg = A.shape[0], SETTINGS[setting]
    z = np.load(out(setting) / "check_vectors.npz")
    rng = np.random.default_rng(7)
    sets = check_sets(setting, n)
    from gensim.models import Word2Vec

    m = Word2Vec(sg=1, hs=0, negative=NEG, workers=1, seed=0, compute_loss=True, **(cfg | {"vector_size": 20}))
    m.build_vocab(keys(n)[walks(A, np.random.default_rng([SEED, 0]))].tolist())  # same tables as the target
    order = np.array([int(k) for k in m.wv.index_to_key])
    work = np.zeros(20, dtype=np.float32)
    res = {}
    if only:
        sets = {only: sets[only]}
    for name, (U, V) in sets.items():
        m.wv.vectors[:] = U[order].astype(np.float32)
        m.syn1neg[:] = V[order].astype(np.float32)
        losses = []
        for c in range(worker, N_CHECK, workers):
            sent = keys(n)[walks(A, np.random.default_rng([99, c]))]
            tot = 0.0
            for b in range(0, len(sent), LC_BATCH):
                m.running_training_loss = 0.0
                train_batch_sg(m, sent[b:b + LC_BATCH].tolist(), 0.0, work, True)
                tot += m.running_training_loss
            losses.append(tot)
        res[name] = np.array(losses)
    tag = ("_" + only if only else "") + (f"_b{LC_BATCH}" if LC_BATCH != 25 else "")
    np.savez(out(setting) / f"losscheck{tag}_w{worker}.npz", **{k + (f"_b{LC_BATCH}" if LC_BATCH != 25 else ""): v for k, v in res.items()})
    print(f"[losscheck {setting} w{worker}] {len(next(iter(res.values())))} corpora, batch {LC_BATCH}", flush=True)


def table_loss(J, Nn, U, V) -> float:
    """Gensim's reported-loss convention (table, |x| >= 6 skipped, negatives read at -x): what the
    loss check compares against."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tab = torch.log(torch.sigmoid((torch.arange(1000, dtype=torch.float32) / 1000 * 2 - 1) * 6)).double().to(dev)
    Vt = torch.tensor(V, dtype=torch.float32, device=dev)
    tot = 0.0
    for i in range(0, U.shape[0], 2000):
        x = torch.tensor(U[i:i + 2000], dtype=torch.float32, device=dev) @ Vt.T
        inside = x.abs() < 6
        lp = torch.where(inside, -tab[((x + 6) * 83).long().clamp(0, 999)], 0)
        ln = torch.where(inside, -tab[((-x + 6) * 83).long().clamp(0, 999)], 0)
        tot += float((torch.tensor(J[i:i + 2000], device=dev) * lp + torch.tensor(Nn[i:i + 2000], device=dev) * ln).sum())
    return tot


def solver_loss(J, Nn, U, V, clamp: bool = False) -> dict:
    """E[L] as the solver minimizes it, and the weight Gensim's +-6 skip cannot move (GPU, float64)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Vt = torch.tensor(V, dtype=torch.float64, device=dev)
    tot = pos6 = neg6 = 0.0
    for i in range(0, U.shape[0], 2000):
        x = torch.tensor(U[i:i + 2000], dtype=torch.float64, device=dev) @ Vt.T
        xt = A_EFF * (x.clamp(-6, 6) if clamp else x) + B_EFF
        Jc, Nc = torch.tensor(J[i:i + 2000], device=dev), torch.tensor(Nn[i:i + 2000], device=dev)
        tot += float((Jc * torch.nn.functional.softplus(-xt) + Nc * torch.nn.functional.softplus(xt)).sum())
        pos6 += float(Jc[x <= -6].sum())
        neg6 += float(Nc[x >= 6].sum())
    return dict(loss=tot, pos_beyond_6=pos6 / J.sum(), neg_beyond_6=neg6 / Nn.sum())


def stage_eval(setting: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    o, z = out(setting), np.load(out(setting) / "setup.npz")
    deg, live = z["degree"], z["kappa"] > 0
    J, Nn = load_target(setting)
    runs = {}
    for f in sorted(o.glob("*_s*.npz")):
        if f.stem.split("_")[0] not in ("opt", "normal", "fresh"):
            continue
        r = np.load(f, allow_pickle=True)
        runs[f.stem] = dict(bal=balanced(r["U"][live], r["V"][live]), raw=np.linalg.norm(r["U"][live], axis=1),
                            **solver_loss(J, Nn, r["U"], r["V"], clamp=setting in CLAMP6))
    checks = {}
    cv = np.load(o / "check_vectors.npz")
    n = J.shape[0]
    frozen = check_sets(setting, n)
    parts = [np.load(f) for f in sorted(o.glob("losscheck*_w*.npz"))]
    for name, (U, V) in frozen.items():
        key = name + "_b1" if any(name + "_b1" in p for p in parts) else name  # per-walk reading wins
        mc = np.concatenate([p[key] for p in parts if key in p]) if parts else np.array([])
        form = table_loss(J, Nn, U, V)
        se = mc.std(ddof=1) / np.sqrt(len(mc)) if len(mc) > 1 else np.nan
        checks[f"loss_{name}"] = dict(read_every="1 walk" if key.endswith("_b1") else "25 walks", formula=form, gensim_mean=float(mc.mean()) if len(mc) else None, se=float(se),
                                      corpora=int(len(mc)), rel_diff=float(form / mc.mean() - 1) if len(mc) else None,
                                      passed=bool(len(mc) > 1 and abs(form - mc.mean()) <= 3 * se and abs(form / mc.mean() - 1) <= 1e-3))
    opts = sorted(k for k in runs if k.startswith("opt"))
    x0, _, keep, idx = bin_means(deg[live], runs[opts[0]]["bal"])
    if len(opts) > 1:
        meds = np.array([[np.median(runs[k]["bal"][idx == b]) for b in keep] for k in opts])
        rel = np.array([np.abs(runs[k]["bal"] / runs[opts[0]]["bal"] - 1) for k in opts[1:]])
        checks["starts"] = dict(n=len(opts), max_bin_spread=float((meds.max(0) / meds.min(0) - 1).max()),
                                per_node_median=float(np.median(rel)), per_node_max=float(rel.max()),
                                loss_rel_spread=float(np.ptp([runs[k]["loss"] for k in opts]) / runs[opts[0]]["loss"]),
                                passed=bool((meds.max(0) / meds.min(0) - 1).max() <= 5e-3))
    checks["beyond_6"] = dict(pos=runs[opts[0]]["pos_beyond_6"], neg=runs[opts[0]]["neg_beyond_6"],
                              passed=bool(max(runs[opts[0]]["pos_beyond_6"], runs[opts[0]]["neg_beyond_6"]) <= 0.01))
    worst_opt = max(runs[k]["loss"] for k in opts)
    trained = [k for k in runs if not k.startswith("opt")]
    if trained:
        checks["nothing_lower"] = dict(lowest_trained=min(runs[k]["loss"] for k in trained), worst_optimum=worst_opt,
                                       runs=len(trained), passed=bool(all(runs[k]["loss"] > worst_opt for k in trained)))
    (o / "eval.json").write_text(json.dumps(dict(setting=setting, settings=SETTINGS[setting], nodes=int(live.sum()),
                                                 dropped=int((~live).sum()), checks=checks,
                                                 expected_loss={k: v["loss"] for k, v in runs.items()}), indent=1))
    for k, v in checks.items():
        print(f"{k:14s}", "PASS" if v["passed"] else "FAIL", {a: b for a, b in v.items() if a != "passed"})

    dg = deg[live]
    col = {"opt": "black", "fresh": "tab:blue", "normal": "tab:red"}
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.2))
    ref = runs[opts[0]]["bal"]
    for k, r in runs.items():
        kind = k.split("_")[0]
        x, m, _, _ = bin_means(dg, r["raw" if kind != "opt" else "bal"] / r["raw" if kind != "opt" else "bal"].mean())
        ax[0].plot(x, m, "-", color=col[kind], lw=1.6 if kind == "opt" else 1, alpha=0.9)
        x, m, _, _ = bin_means(dg, r["bal"])
        ax[1].plot(x, m, "-", color=col[kind], lw=1.6 if kind == "opt" else 1, alpha=0.9)
    first = [k for k in runs if k.startswith("normal")][:1]
    if first:
        rn = runs[first[0]]
        ax[0].hexbin(dg, rn["raw"] / rn["raw"].mean(), xscale="log", gridsize=(45, 40), bins="log", cmap="Greys", mincnt=1, zorder=0)
        ax[1].hexbin(dg, rn["bal"], xscale="log", gridsize=(45, 40), bins="log", cmap="Greys", mincnt=1, zorder=0)
        for k in [k for k in runs if not k.startswith("opt")]:
            kind = k.split("_")[0]
            x, m, _, _ = bin_means(dg, runs[k]["bal"] - ref)
            ax[2].plot(x, m, "-", color=col[kind], lw=1)
            if kind == "normal":
                x, m, _, _ = bin_means(dg, runs[k]["raw"] - ref)
                ax[2].plot(x, m, "-", color="tab:orange", lw=1)
        ax[2].hexbin(dg, rn["bal"] - ref, xscale="log", gridsize=(45, 40), bins="log", cmap="Greys", mincnt=1, zorder=0)
        ax[2].axhline(0, color="black", lw=0.8)
        ax[3].hexbin(ref, rn["bal"], gridsize=50, bins="log", cmap="Greys", mincnt=1)
        lo, hi = min(ref.min(), rn["bal"].min()), max(ref.max(), rn["bal"].max())
        ax[3].plot([lo, hi], [lo, hi], color="tab:orange", lw=1)
    ax[0].set(xscale="log", xlabel="degree", ylabel="norm / run mean", title="Fig. 1(c) axis: trained raw, objective balanced")
    ax[1].set(xscale="log", xlabel="degree", ylabel="balanced norm", title="Balanced norms (absolute)")
    ax[2].set(xscale="log", xlabel="degree", ylabel="trained − objective (balanced)",
              title="Training part by degree (orange: raw − objective)")
    ax[3].set(xlabel="objective-part norm", ylabel="trained norm (normal run, balanced)", title="Node by node")
    fig.suptitle(f"BlogCatalog, {LABELS[setting]} ({int(live.sum())} nodes{f', {int((~live).sum())} dropped' if (~live).any() else ''}): "
                 "black = objective part (each solver start), red = normal Gensim runs, blue = fresh-walk runs; "
                 "grey = every node of one normal run")
    fig.tight_layout()
    fig.savefig(o / f"{setting}.png", dpi=120)


def stage_lossreport(setting: str) -> None:
    """Loss check alone (no solver needed), for the diagnostic settings."""
    o = out(setting)
    J, Nn = load_target(setting)
    parts = [np.load(f) for f in sorted(o.glob("losscheck*_w*.npz"))]
    for name, (U, V) in check_sets(setting, J.shape[0]).items():
        key = name + "_b1"
        mc = np.concatenate([p[key] for p in parts if key in p]) if parts else np.array([])
        if len(mc) < 2:
            continue
        f, se = table_loss(J, Nn, U, V), mc.std(ddof=1) / np.sqrt(len(mc))
        print(f"{setting} {name}: formula {f:.0f}  gensim {mc.mean():.0f} +- {se:.0f}  rel {f / mc.mean() - 1:+.2e}  "
              f"({(f - mc.mean()) / se:+.1f} s.e., {len(mc)} corpora)", flush=True)


def stage_summary() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, setting in zip(axes, SETTINGS):
        o = ROOT / "results/sampled_target/blog" / setting
        if not (o / "setup.npz").exists():
            continue
        z = np.load(o / "setup.npz")
        live = z["kappa"] > 0
        dg = z["degree"][live]
        for f in sorted(o.glob("*_s*.npz")):
            kind = f.stem.split("_")[0]
            if kind not in ("opt", "normal", "fresh"):
                continue
            r = np.load(f, allow_pickle=True)
            y = balanced(r["U"][live], r["V"][live]) if kind == "opt" else np.linalg.norm(r["U"][live], axis=1)
            x, m, _, _ = bin_means(dg, y / y.mean())
            ax.plot(x, m, "-", color={"opt": "black", "fresh": "tab:blue", "normal": "tab:red"}[kind],
                    lw=1.8 if kind == "opt" else 1)
        ax.set(xscale="log", xlabel="degree", ylabel="norm / run mean", title=LABELS[setting])
    fig.suptitle("BlogCatalog: objective part (black, balanced) vs normal Gensim (red, raw) and fresh walks (blue, raw)")
    fig.tight_layout()
    fig.savefig(ROOT / "results/sampled_target/blog/summary.png", dpi=130)


if __name__ == "__main__":
    st, a = sys.argv[1], sys.argv[2:]
    {"setup": lambda: stage_setup(a[0]), "target": lambda: stage_target(a[0]),
     "optimum": lambda: stage_optimum(a[0], int(a[1]), free=len(a) > 2 and a[2] == "free"), "train": lambda: stage_train(a[0], a[1], int(a[2])),
     "losscheck": lambda: stage_losscheck(a[0], int(a[1]), int(a[2]), a[3] if len(a) > 3 else None), "eval": lambda: stage_eval(a[0]),
     "lossreport": lambda: stage_lossreport(a[0]), "summary": stage_summary}[st]()
