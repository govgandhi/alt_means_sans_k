"""Link prediction: Gensim's trained vectors vs the optimum of the expected loss (PLAN.md 5.2).

Protocol (written before running): archive/analysis_stale_20261211/linkpred_protocol.md.
Stages (outputs in OUT = results/sampled_target/linkpred/split{K}/):
  split K       hold out 10% of edges, keeping a random spanning tree so every node keeps an edge and
                the graph stays connected; uniform and degree-matched non-edges     split.npz, train_graph.npz
  check K       leakage and theory checks on the training graph's exact target     checks.json
  score K       AUC and average precision of every run and baseline                 scores.json
Training graph stages are blog.py's, with BLOG_GRAPH=OUT/train_graph.npz BLOG_OUT=OUT
(scripts/sampled_target/run_linkpred.sh). Env LP_FULL = .npz of another full graph (toy test only).
Run: python scripts/sampled_target/linkpred.py split 0
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
TEST_FRACTION, NEAREST = 0.10, 20
OUT_BASE = Path(os.environ.get("LP_OUT", ROOT / "results/sampled_target/linkpred"))


def out(k: int) -> Path:
    p = OUT_BASE / f"split{k}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def full_graph() -> sp.csr_array:
    if os.environ.get("LP_FULL"):
        return sp.csr_array(sp.load_npz(os.environ["LP_FULL"])).astype(np.float64)
    os.environ.pop("BLOG_GRAPH", None)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blog import graph

    return graph()


def edge_set(A: sp.csr_array) -> set:
    i, j = sp.triu(A, 1).nonzero()
    return set(zip(i.tolist(), j.tolist()))


def stage_split(k: int) -> None:
    A = full_graph()
    n = A.shape[0]
    rng = np.random.default_rng([2026, 12, k])
    iu, ju = sp.triu(A, 1).nonzero()
    w = sp.csr_array((rng.random(len(iu)) + 1, (iu, ju)), shape=(n, n))  # +1: no zero weights
    tree = sp.csgraph.minimum_spanning_tree(w)
    ti, tj = tree.nonzero()
    in_tree = set(zip(np.minimum(ti, tj).tolist(), np.maximum(ti, tj).tolist()))
    assert len(in_tree) == n - 1, "full graph is not connected"
    free = np.array([e for e in zip(iu.tolist(), ju.tolist()) if e not in in_tree])
    m_test = int(round(TEST_FRACTION * len(iu)))
    test = free[rng.choice(len(free), m_test, replace=False)]
    keep = np.ones(len(iu), dtype=bool)
    pos = {e: t for t, e in enumerate(zip(iu.tolist(), ju.tolist()))}
    keep[[pos[tuple(e)] for e in test.tolist()]] = False
    At = sp.csr_array((np.ones(2 * keep.sum()), (np.r_[iu[keep], ju[keep]], np.r_[ju[keep], iu[keep]])), shape=(n, n))
    deg = np.asarray(At.sum(1)).ravel()
    full = edge_set(A)

    def non_edge(a: int, b: int) -> bool:
        return a != b and (min(a, b), max(a, b)) not in full

    uni = []
    while len(uni) < m_test:
        a, b = rng.integers(0, n, 2)
        if non_edge(int(a), int(b)):
            uni.append((int(a), int(b)))
    # degree-matched: keep one endpoint (random side), replace the other by a node of similar training
    # degree (one of the NEAREST nodes closest in degree, window doubled until one is not linked to the kept one)
    order = np.argsort(deg, kind="stable")
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    dm, replaced = [], []
    for a, b in test.tolist():
        if rng.random() < 0.5:
            a, b = b, a
        width, c = NEAREST, None  # hubs: every nearby node may be linked to a, so widen until one is not
        while c is None and width <= n:
            lo = min(max(rank[b] - width // 2, 0), n - width)
            c = next((int(x) for x in rng.permutation(order[lo:lo + width]) if non_edge(a, int(x))), None)
            width *= 2
        if c is None:
            raise RuntimeError(f"no degree-matched non-edge for ({a}, {b})")
        dm.append((a, c))
        replaced.append(b)
    sp.save_npz(out(k) / "train_graph.npz", sp.csr_matrix(At))
    np.savez(out(k) / "split.npz", test=test, uniform=np.array(uni), matched=np.array(dm), train_degree=deg,
             full_degree=np.asarray(A.sum(1)).ravel())
    ratio = deg[np.array(dm)[:, 1]] / deg[np.array(replaced)]
    print(f"[split {k}] {n} nodes, {len(iu)} edges, {m_test} held out, train min degree {deg.min():.0f}; matched node "
          f"degree / replaced node degree: median {np.median(ratio):.3f}, 5-95% {np.percentile(ratio, 5):.2f}-{np.percentile(ratio, 95):.2f}", flush=True)


def stage_check(k: int) -> None:
    """Leakage and theory checks; needs blog.py setup + target on the training graph."""
    o = out(k)
    z = np.load(o / "split.npz")
    At = sp.csr_array(sp.load_npz(o / "train_graph.npz"))
    test = z["test"]
    res = dict(test_edges_in_train=int(At[test[:, 0], test[:, 1]].sum()),
               train_connected=bool(sp.csgraph.connected_components(At)[0] == 1),
               train_min_degree=int(np.asarray(At.sum(1)).min()))
    for s in ("defaults", "murray", "sw"):
        f = o / s / "target.npy"
        if not f.exists():
            continue
        J = np.load(f, mmap_mode="r")[0]
        jt = np.array([J[a, b] for a, b in test])
        res[s] = dict(test_pairs_J_zero=float((jt == 0).mean()), test_pairs_J_median=float(np.median(jt)))
    res["passed"] = bool(res["test_edges_in_train"] == 0 and res["train_connected"] and res["train_min_degree"] >= 1
                         and all(res[s]["test_pairs_J_zero"] == 1.0 for s in ("murray",) if s in res)
                         and all(res[s]["test_pairs_J_zero"] < 0.01 for s in ("defaults", "sw") if s in res))
    (o / "checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def avg_precision(pos: np.ndarray, neg: np.ndarray) -> float:
    s = np.r_[pos, neg]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s, kind="stable")
    hits = np.cumsum(y[o])
    return float((hits / np.arange(1, len(s) + 1))[y[o] == 1].mean())


def balanced_factors(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s)


def pair_scores(U: np.ndarray, V: np.ndarray, Ub: np.ndarray, Uc: np.ndarray, pairs: np.ndarray) -> dict:
    a, b = pairs[:, 0], pairs[:, 1]
    dot = 0.5 * ((U[a] * V[b]).sum(1) + (U[b] * V[a]).sum(1))

    def cos(X):
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-300)
        return (Xn[a] * Xn[b]).sum(1)

    return {"dot_uv": dot, "cos_center": cos(Uc), "cos_balanced": cos(Ub)}


def stage_score(k: int) -> None:
    o = out(k)
    z = np.load(o / "split.npz")
    At = sp.csr_array(sp.load_npz(o / "train_graph.npz"))
    deg = z["train_degree"]
    test = z["test"]
    res = {}
    for neg_kind in ("uniform", "matched"):
        neg = z[neg_kind]
        cn = lambda p: np.asarray(At[p[:, 0]].multiply(At[p[:, 1]]).sum(1)).ravel()
        pa = lambda p: deg[p[:, 0]] * deg[p[:, 1]]
        res[neg_kind] = {"baselines": {name: dict(auc=auc(f(test), f(neg)), ap=avg_precision(f(test), f(neg)))
                                       for name, f in (("common_neighbours", cn), ("pref_attachment", pa))}}
    for s in ("defaults", "murray", "sw"):
        if not (o / s / "setup.npz").exists():
            continue
        live = np.load(o / s / "setup.npz")["kappa"] > 0
        for neg_kind in ("uniform", "matched"):
            neg = z[neg_kind]
            ok_p, ok_n = live[test].all(1), live[neg].all(1)
            runs = {}
            for f in sorted(o.glob(f"{s}/*_s*.npz")):
                kind = f.stem.split("_")[0]
                if kind not in ("opt", "normal"):
                    continue
                r = np.load(f, allow_pickle=True)
                U, V = r["U"], r["V"]
                Ub = balanced_factors(U[live], V[live])
                Ubf = np.zeros((U.shape[0], Ub.shape[1]))
                Ubf[live] = Ub
                # cos_center: the vectors a user would take (Gensim raw U; the optimum has only the balanced gauge)
                sp_, sn = (pair_scores(U, V, Ubf, Ubf if kind == "opt" else U, x) for x in (test[ok_p], neg[ok_n]))
                runs[f.stem] = {m: dict(auc=auc(sp_[m], sn[m]), ap=avg_precision(sp_[m], sn[m])) for m in sp_}
            res[neg_kind][s] = dict(dropped_pos=int((~ok_p).sum()), dropped_neg=int((~ok_n).sum()), runs=runs)
    (o / "scores.json").write_text(json.dumps(res, indent=1))
    for neg_kind, v in res.items():
        print(f"== {neg_kind} non-edges ==  baselines: " + "  ".join(f"{b} AUC {x['auc']:.4f}" for b, x in v["baselines"].items()))
        for s in ("defaults", "murray", "sw"):
            if s not in v:
                continue
            for m in ("dot_uv", "cos_center", "cos_balanced"):
                row = {kind: [r[m]["auc"] for name, r in v[s]["runs"].items() if name.startswith(kind)] for kind in ("opt", "normal")}
                print(f"  {s:9s} {m:12s} " + "  ".join(f"{kind} AUC {np.mean(x):.4f} (n={len(x)}, range {np.ptp(x):.4f})"
                                                        for kind, x in row.items() if x) + f"  dropped pos {v[s]['dropped_pos']}")


if __name__ == "__main__":
    st, k = sys.argv[1], int(sys.argv[2])
    {"split": stage_split, "check": stage_check, "score": stage_score}[st](k)
