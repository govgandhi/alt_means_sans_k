"""Step 1: optimal vs trained norms on one sampled BA graph (Stage 0 settings).

analysis/sampled_target_stage0_protocol.md. Graph: networkx BA(N, m=5, seed 0). Settings: fixed
window 5, ns_exponent 1, sample 0, k = 5, 10 walks per node of length 80, d = 100, alpha
0.025 -> 0.0001, 5 epochs, workers 1. One vocabulary corpus (its own seed) fixes Gensim's
negative table q for every run, so all runs share one target.

Stages (outputs in results/sampled_target/step1/):
  vocab            .venv      graph degrees + Gensim's q (node order)        -> setup.npz
  optimum S        .venv-toy  rank-d minimizer of the expected loss, start S  -> opt_s{S}.npz
  train MODE S     .venv      Gensim, MODE = ordinary (one corpus, reused) or
                              fresh (new walks every epoch), seed S          -> {MODE}_s{S}.npz
  eval             either     norms, start agreement, expected losses, +-6 share
                                                                             -> step1.{json,png}
The solver minimizes the smooth version of Gensim's sigmoid read-out, sigma(0.996 x - 0.030)
(table index int((x + 6) * 83), half-bin floor), see check_loss_formula.py. eval scores every
vector set on the exact Gensim-table loss, including the |x| >= 6 skip.
Run: scripts/sampled_target/run_step1.sh [N]
"""

import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
N = int(sys.argv[-1]) if sys.argv[-1].isdigit() and int(sys.argv[-1]) >= 100 else 10_000
OUT = ROOT / f"results/sampled_target/step1/N{N}"
M_BA, R, L, WIN, NEG, D, EPOCHS = 5, 10, 80, 5, 5, 100, 5
A_EFF, B_EFF = 83 * 0.012, 83 * 0.012 * 6 - 6 - 0.006
KEYS = np.array([str(i) for i in range(N)], dtype=object)


def graph() -> sp.csr_array:
    G = nx.barabasi_albert_graph(N, M_BA, seed=0)
    return nx.to_scipy_sparse_array(G, nodelist=range(N), format="csr", dtype=np.float64)


def walks(A: sp.csr_array, rng: np.random.Generator) -> np.ndarray:
    indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    w = np.empty((N * R, L), dtype=np.int64)
    w[:, 0] = np.repeat(np.arange(N), R)
    for t in range(1, L):
        cur = w[:, t - 1]
        deg = indptr[cur + 1] - indptr[cur]
        w[:, t] = indices[indptr[cur] + (rng.random(len(cur)) * deg).astype(np.int64)]
    return w


def expected_counts(A: sp.csr_array, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = sp.diags(1 / A.sum(1)) @ A
    s = [np.full(N, 1 / N)]
    for _ in range(L - 1):
        s.append(P.T @ s[-1])
    s = np.array(s)
    J, Pr = np.zeros((N, N)), sp.eye(N, format="csr")
    for r in range(1, WIN + 1):
        Pr = (P @ Pr) if r > 1 else P.toarray()
        J += s[: L - r].sum(0)[:, None] * Pr
    J = (J + J.T) * (R * N)
    Nn = NEG * q[None, :] * (J.sum(1, keepdims=True) - J)
    return J, Nn


def balanced(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def solver_loss(J: np.ndarray, Nn: np.ndarray, U: np.ndarray, V: np.ndarray) -> dict:
    """E[L] exactly as the solver minimizes it, plus the weight Gensim's +-6 skip cannot move."""
    tot, outside_pos, outside_neg = 0.0, 0.0, 0.0
    for i in range(0, N, 1000):
        x = U[i:i + 1000] @ V.T
        xt = A_EFF * x + B_EFF
        tot += float((J[i:i + 1000] * np.logaddexp(0, -xt) + Nn[i:i + 1000] * np.logaddexp(0, xt)).sum())
        outside_pos += float(J[i:i + 1000][x <= -6].sum())
        outside_neg += float(Nn[i:i + 1000][x >= 6].sum())
    return dict(loss=tot, pos_weight_below_minus6=outside_pos / J.sum(), neg_weight_above_6=outside_neg / Nn.sum())


def stage_vocab() -> None:
    from gensim.models import Word2Vec

    A = graph()
    m = Word2Vec(vector_size=D, window=WIN, shrink_windows=False, sg=1, hs=0, negative=NEG,
                 ns_exponent=1.0, sample=0, min_count=1, workers=1, seed=0)
    m.build_vocab(KEYS[walks(A, np.random.default_rng([12345]))].tolist())
    cum = m.cum_table.astype(np.int64)
    slots = np.diff(np.concatenate([[-1], cum[:-1], [cum[-1] - 1]]))
    order = np.array([int(k) for k in m.wv.index_to_key])
    q = np.empty(N)
    q[order] = slots / cum[-1]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "setup.npz", degree=np.asarray(A.sum(1)).ravel(), q=q)


def bins_of(deg: np.ndarray) -> list[tuple[int, int]]:
    e = [M_BA, M_BA + 1, 2 * M_BA, 4 * M_BA, 8 * M_BA, 16 * M_BA, 10**9]
    return [(lo, hi) for lo, hi in zip(e[:-1], e[1:]) if ((deg >= lo) & (deg < hi)).any()]


def bin_medians(deg: np.ndarray, v: np.ndarray) -> list[float]:
    return [float(np.median(v[(deg >= lo) & (deg < hi)])) for lo, hi in bins_of(deg)]


def stage_optimum(start: int) -> None:
    """GPU float32: Adam warm-up, then L-BFGS blocks with a score-preserving rebalance between
    blocks (the loss sees only UV^T, so rebalancing changes nothing but the conditioning).
    Stops when a block lowers the loss by < 1e-8 relative and moves no bin median by > 0.05%."""
    import torch

    setup = np.load(OUT / "setup.npz")
    deg = setup["degree"]
    t0 = time.perf_counter()
    J, Nn = expected_counts(graph(), setup["q"])
    print(f"[opt s{start}] target built in {time.perf_counter() - t0:.0f}s", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    scale = float(J.sum() + Nn.sum())
    Jt = torch.tensor(J / scale, dtype=torch.float32, device=dev)
    Nt = torch.tensor(Nn / scale, dtype=torch.float32, device=dev)
    del J, Nn
    g = torch.Generator().manual_seed(start)
    U = (0.1 * torch.randn(N, D, generator=g)).to(dev).requires_grad_()
    V = (0.1 * torch.randn(N, D, generator=g)).to(dev).requires_grad_()
    lsig = torch.nn.functional.logsigmoid

    def lossf():
        x = A_EFF * (U @ V.T) + B_EFF
        return -(Jt * lsig(x) + Nt * lsig(-x)).sum()

    def rebalance():
        u, v = U.detach().cpu().double(), V.detach().cpu().double()
        qu, ru = torch.linalg.qr(u)
        qv, rv = torch.linalg.qr(v)
        a, s, bt = torch.linalg.svd(ru @ rv.T)
        U.data = (qu @ a * s.sqrt()).float().to(dev)
        V.data = (qv @ bt.T * s.sqrt()).float().to(dev)
        return np.linalg.norm(U.data.cpu().numpy(), axis=1)

    t0, hist = time.perf_counter(), []
    adam = torch.optim.Adam([U, V], lr=0.02)
    for it in range(1500):
        adam.zero_grad()
        loss = lossf()
        loss.backward()
        adam.step()
        if it % 250 == 0:
            print(f"[opt s{start}] adam {it:4d}  loss {loss.item():.9f}  {time.perf_counter() - t0:.0f}s", flush=True)
    prev_loss, prev_med = np.inf, None
    for block in range(80):
        norms = rebalance()
        opt = torch.optim.LBFGS([U, V], lr=1, max_iter=100, history_size=50, tolerance_grad=0,
                                tolerance_change=0, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = lossf()
            loss.backward()
            return loss

        opt.step(closure)
        cur = float(closure().detach())
        gmax = float(max(U.grad.abs().max(), V.grad.abs().max()))
        med = np.array(bin_medians(deg, rebalance()))
        dmed = float(np.abs(med / prev_med - 1).max()) if prev_med is not None else np.inf
        dloss = (prev_loss - cur) / abs(cur)
        hist.append((block, cur, gmax, dmed))
        print(f"[opt s{start}] lbfgs block {block:2d}  loss {cur:.9f}  rel drop {dloss:.1e}  "
              f"grad_max {gmax:.1e}  max bin-median move {dmed:.2e}  {time.perf_counter() - t0:.0f}s  "
              f"medians {np.round(med, 3).tolist()}", flush=True)
        if dloss < 1e-8 and dmed < 5e-4:
            break
        prev_loss, prev_med = cur, med
    rebalance()
    np.savez(OUT / f"opt_s{start}.npz", U=U.detach().cpu().double().numpy(),
             V=V.detach().cpu().double().numpy(), hist=np.array(hist), solve_s=time.perf_counter() - t0)
    print(f"[opt s{start}] done in {time.perf_counter() - t0:.0f}s", flush=True)


def stage_train(mode: str, seed: int) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from gensim.models import Word2Vec
    from gensim_training import require_correct_blas

    require_correct_blas()
    A = graph()

    class Fresh:
        def __init__(self):
            self.epoch = 0

        def __iter__(self):
            rng = np.random.default_rng([seed, self.epoch])
            self.epoch += 1
            yield from KEYS[walks(A, rng)].tolist()

    corpus = Fresh() if mode == "fresh" else KEYS[walks(A, np.random.default_rng([seed, 0]))].tolist()
    m = Word2Vec(vector_size=D, window=WIN, shrink_windows=False, sg=1, hs=0, negative=NEG,
                 ns_exponent=1.0, sample=0, min_count=1, workers=1, seed=seed,
                 alpha=0.025, min_alpha=0.0001)
    m.build_vocab(KEYS[walks(A, np.random.default_rng([12345]))].tolist())
    t0 = time.perf_counter()
    m.train(corpus, total_examples=N * R, epochs=EPOCHS)
    idx = np.array([m.wv.key_to_index[str(i)] for i in range(N)])
    np.savez(OUT / f"{mode}_s{seed}.npz", U=m.wv.vectors[idx].astype(np.float64),
             V=m.syn1neg[idx].astype(np.float64), train_s=time.perf_counter() - t0)


def stage_eval() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    setup = np.load(OUT / "setup.npz")
    deg, q = setup["degree"], setup["q"]
    J, Nn = expected_counts(graph(), q)
    runs = {}
    for f in sorted(OUT.glob("*_s*.npz")):
        z = np.load(f, allow_pickle=True)
        runs[f.stem] = dict(norm=balanced(z["U"], z["V"]), raw=np.linalg.norm(z["U"], axis=1),
                            **solver_loss(J, Nn, z["U"], z["V"]))
    bins = bins_of(deg)
    counts = [int(((deg >= lo) & (deg < hi)).sum()) for lo, hi in bins]
    med = {k: bin_medians(deg, v["norm"]) for k, v in runs.items()}
    med_raw = {k: bin_medians(deg, v["raw"]) for k, v in runs.items() if not k.startswith("opt")}
    o0, o1 = runs["opt_s0"]["norm"], runs["opt_s1"]["norm"]
    rel = np.abs(o0 / o1 - 1)
    c2_bins = [abs(a / b - 1) for a, b, n in zip(med["opt_s0"], med["opt_s1"], counts) if n >= 20]
    opt_loss = max(runs["opt_s0"]["loss"], runs["opt_s1"]["loss"])
    gensim = [k for k in runs if not k.startswith("opt")]
    c5 = {k: [m / o for m, o, n in zip(med[k], med["opt_s0"], counts) if n >= 50] for k in runs if k.startswith("fresh")}
    pc = J / J.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(pc > 0, pc * np.log(pc / q[None, :]), 0).sum(1)
    res = dict(N=N, bins=bins, nodes_per_bin=counts, median_balanced=med, median_raw=med_raw,
               expected_loss={k: v["loss"] for k, v in runs.items()},
               C2=dict(max_bin_median_diff=max(c2_bins), per_node_max=float(rel.max()),
                       per_node_median=float(np.median(rel)), passed=bool(max(c2_bins) <= 5e-3)),
               C3=dict(pos_below_m6=runs["opt_s0"]["pos_weight_below_minus6"],
                       neg_above_6=runs["opt_s0"]["neg_weight_above_6"],
                       passed=bool(max(runs["opt_s0"]["pos_weight_below_minus6"], runs["opt_s0"]["neg_weight_above_6"]) <= 0.01)),
               C4=dict(lowest_gensim=min(runs[k]["loss"] for k in gensim), worst_opt=opt_loss,
                       passed=bool(all(runs[k]["loss"] > opt_loss for k in gensim))),
               C5=dict(ratios=c5, passed=bool(all(abs(r - 1) <= 0.03 for v in c5.values() for r in v))),
               H1=dict(spearman=float(spearmanr(o0, kl)[0]), passed=bool(spearmanr(o0, kl)[0] >= 0.85)))
    OUT.joinpath("step1.json").write_text(json.dumps(res, indent=1))
    for c in ("C2", "C3", "C4", "C5", "H1"):
        print(c, "PASS" if res[c]["passed"] else "FAIL", {k: v for k, v in res[c].items() if k not in ("passed", "ratios")})

    mid = [np.median(deg[(deg >= lo) & (deg < hi)]) for lo, hi in bins]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    sets = [("opt", med, "black", "Optimum (exact objective, d = 100)"),
            ("fresh", med, "tab:blue", "Gensim, fresh walks each epoch"),
            ("ordinary", med, "tab:red", "Gensim, one corpus reused"),
            ("ordinary", med_raw, "tab:orange", "Gensim, one corpus reused, raw norms")]
    for kind, table, col, lab in sets:
        m = np.array([table[k] for k in table if k.startswith(kind)])
        ax.plot(mid, m.mean(0), "o-", color=col, lw=2, label=lab)
        ax.fill_between(mid, m.min(0), m.max(0), color=col, alpha=0.25)
    ax.set(xscale="log", xlabel="Degree (bin median)", ylabel="Median norm in degree bin",
           title=f"Sampled BA, N = {N:,}, m = {M_BA}, Stage 0 settings\n(band = range over 2 solver starts or 5 seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "step1.png", dpi=150)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "vocab":
        stage_vocab()
    elif stage == "optimum":
        stage_optimum(int(sys.argv[2]))
    elif stage == "train":
        stage_train(sys.argv[2], int(sys.argv[3]))
    elif stage == "eval":
        stage_eval()
