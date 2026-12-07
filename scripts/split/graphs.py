"""Stage 1 figure (analysis/structure_noise_split.md): five expected graphs with no degree in the objective.

Graphs G1-G5 (expected BA as K = 1; DCSBM variants), all Omega_ij = theta_i theta_j B_ab, so theta_i
cancels from the SGNS optimum. Fixed training: Gensim defaults, sample = 0, W = 10, L = 80, stationary
starts, N = 10^4. G2 reuses the existing runs of scripts/split/dcsbm.py.

Stages:
  theory           exact optimum for every graph + gate -> results/split/graphs/{G}_theory.npz, gate.json
  corpus G S       walks -> data/derived/split/graphs/{G}_s{S}.npz
  check G          block-pair lag counts of corpus seed 0 vs the exact formula -> {G}_check.json
  train G S        Gensim -> results/split/graphs/{G}_vec_s{S}.npz
  eval             split, rules R1-R4, leak bound -> results/split/graphs/eval.json
Run: .venv/bin/python -I scripts/split/graphs.py STAGE [G] [SEED]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcsbm import D, NEG, RHO, WIN, balanced  # noqa: E402
from dcsbm import graph as g2_graph  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT, DATA = ROOT / "results/split/graphs", ROOT / "data/derived/split/graphs"
N, W, L = 10_000, 10, 80
SEEDS = (0, 1, 2)
NAMES = ("G1", "G2", "G3", "G4", "G5")


def pareto(exponent, seed=0):
    return (1 - np.random.default_rng(seed).random(N)) ** (-1 / (exponent - 1))


def equal_blocks(K):
    return np.repeat(np.arange(K), [N - (K - 1) * (N // K)] + [N // K] * (K - 1))


def sym(K, mu):
    return np.full((K, K), mu / (K - 1)) + np.eye(K) * (1 - mu - mu / (K - 1))


def graph(name):
    if name == "G1":
        theta = np.load(ROOT / "data/derived/step0/ba_walks_s0.npz")["strength"].astype(float)
        return theta, np.zeros(N, dtype=int), np.ones((1, 1))
    if name == "G2":
        return g2_graph()
    if name == "G3":
        K = 10
        w = 1.3 ** np.arange(K)
        sizes = np.floor(N * w / w.sum()).astype(int)
        sizes[-1] += N - sizes.sum()
        return pareto(3), np.repeat(np.arange(K), sizes), 0.02 + np.diag(np.linspace(0.1, 1.0, K))
    if name == "G4":
        return pareto(3), equal_blocks(3), np.full((3, 3), 0.4) - np.eye(3) * 0.2
    if name == "G5":
        return pareto(2.5), equal_blocks(3), sym(3, 0.2)
    raise ValueError(name)


def exact(theta, g, B):
    K = B.shape[0]
    kappa = np.array([theta[g == a].sum() for a in range(K)])
    d = B @ kappa
    T = B * kappa[None, :] / d[:, None]
    Tr = [np.linalg.matrix_power(T, r) for r in range(1, WIN + 1)]
    G = d[:, None] / kappa[None, :] * sum(RHO[r] * (L - (r + 1)) * Tr[r] for r in range(WIN))
    m = G @ kappa
    q = (theta * d[g]) ** 0.75
    q /= q.sum()
    frac = theta[None, :] * G[:, g] / m[:, None]
    R = np.log(frac) - np.log(NEG) - np.log(q)[None, :] - np.log(1 - frac)
    n = np.bincount(g, minlength=K).astype(float)
    Us, S, _ = np.linalg.svd(np.sqrt(n)[:, None] * R, full_matrices=False)
    C = Us * np.sqrt(S) / np.sqrt(n)[:, None]
    strength = theta * d[g]
    return dict(theta=theta, g=g, B=B, T=T, G=G, R=R, q=q, n_a=np.linalg.norm(C, axis=1), C=C,
                degree=strength * 10 / strength.mean(), kappa=kappa, sizes=n)


def theory():
    OUT.mkdir(parents=True, exist_ok=True)
    res, levels = {}, []
    for name in NAMES:
        t = exact(*graph(name))
        np.savez_compressed(OUT / f"{name}_theory.npz", **t)
        res[name] = {"n_a": t["n_a"].round(4).tolist(), "block_sizes": t["sizes"].astype(int).tolist(),
                     "degree_range": [float(t["degree"].min()), float(t["degree"].max())]}
        levels += t["n_a"].tolist()
    old = np.load(ROOT / "results/split/dcsbm_theory.npz")["n_a"]
    res["G2_matches_stored_theory"] = float(np.abs(np.load(OUT / "G2_theory.npz")["n_a"] - old).max())
    res["span"] = float(max(levels) / min(levels) - 1)
    res["gate_pass"] = res["span"] >= 0.15
    (OUT / "gate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def walks_path(name, seed):
    return ROOT / f"data/derived/split/dcsbm_walks_s{seed}.npz" if name == "G2" else DATA / f"{name}_s{seed}.npz"


def corpus(name, seed):
    t = np.load(OUT / f"{name}_theory.npz")
    theta, g, B, T = t["theta"], t["g"], t["B"], t["T"]
    K = B.shape[0]
    rng = np.random.default_rng(7000 + seed)
    members = [np.flatnonzero(g == a) for a in range(K)]
    cdf = [np.cumsum(theta[m]) / theta[m].sum() for m in members]
    kappa = t["kappa"]
    pblock = kappa * (B @ kappa) / (kappa * (B @ kappa)).sum()
    nw = W * N
    blk = rng.choice(K, size=nw, p=pblock)
    walks = np.empty((nw, L), dtype=np.int32)
    cT = np.cumsum(T, axis=1)
    for step in range(L):
        if step > 0:
            u = rng.random(nw)
            nxt = np.empty(nw, dtype=int)
            for a in range(K):
                s = blk == a
                nxt[s] = np.searchsorted(cT[a], u[s])
            blk = np.minimum(nxt, K - 1)
        u = rng.random(nw)
        for a in range(K):
            s = blk == a
            walks[s, step] = members[a][np.minimum(np.searchsorted(cdf[a], u[s]), len(members[a]) - 1)]
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(walks_path(name, seed), walks=walks)
    print(f"{name} corpus {seed}: {walks.size} tokens", flush=True)


def check(name):
    t = np.load(OUT / f"{name}_theory.npz")
    g, G, kappa = t["g"], t["G"], t["kappa"]
    K = G.shape[0]
    walks = np.load(walks_path(name, 0))["walks"]
    emp = np.zeros((K, K))
    for r in range(1, WIN + 1):
        a, b = g[walks[:, :-r]].ravel(), g[walks[:, r:]].ravel()
        emp += RHO[r - 1] * np.bincount(a * K + b, minlength=K * K).reshape(K, K)
    pred = G * np.outer(kappa, kappa)
    emp, pred = emp / emp.sum(), pred / pred.sum()
    res = {"max_abs_diff": float(np.abs(emp - pred).max()), "max_rel_diff_cells_over_1pct":
           float(np.max(np.abs(emp / pred - 1)[pred > 0.01])) if (pred > 0.01).any() else None}
    (OUT / f"{name}_check.json").write_text(json.dumps(res, indent=1))
    print(name, res, flush=True)


def vec_path(name, seed):
    return ROOT / f"results/split/dcsbm_vec_s{seed}.npz" if name == "G2" else OUT / f"{name}_vec_s{seed}.npz"


def train(name, seed):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gensim.models import Word2Vec
    from gensim_training import require_correct_blas
    from threadpoolctl import threadpool_limits
    out = vec_path(name, seed)
    if out.exists():
        return
    walks = np.load(walks_path(name, seed))["walks"]
    names = np.array([f"n{i}" for i in range(N)], dtype=object)
    sents = [names[w].tolist() for w in walks]
    require_correct_blas()
    with threadpool_limits(1):
        m = Word2Vec(vector_size=D, window=WIN, shrink_windows=True, negative=NEG, ns_exponent=0.75, sample=0,
                     min_count=5, sg=1, hs=0, alpha=0.025, min_alpha=1e-4, workers=1, seed=seed, epochs=5)
        m.build_vocab(sents)
        m.train(sents, total_examples=len(sents), epochs=5)
    ids = np.array([int(t[1:]) for t in m.wv.index_to_key])
    np.savez_compressed(out, ids=ids, U=m.wv.vectors, V=m.syn1neg)
    print(f"{name} trained seed {seed}: {len(ids)} nodes", flush=True)


def split_run(name, seed, t):
    z = np.load(vec_path(name, seed))
    ids = z["ids"]
    Ub, Vb = balanced(z["U"].astype(float), z["V"].astype(float))
    U, V = np.full((N, D), np.nan), np.full((N, D), np.nan)
    U[ids], V[ids] = Ub, Vb
    K = t["R"].shape[0]
    w = np.sqrt(t["q"][ids])[:, None]
    Cfit = np.array([np.linalg.lstsq(Vb * w, t["R"][a, ids] * w[:, 0], rcond=None)[0] for a in range(K)])
    Qs = np.linalg.qr(Cfit.T)[0]
    p = U @ Qs
    return dict(U=U, V=V, Qs=Qs, pn=np.linalg.norm(p, axis=1), o2=(U**2).sum(1) - (p**2).sum(1))


def log_bins(x, nmin):
    e = np.logspace(np.log10(np.nanmin(x)), np.log10(np.nanmax(x)) + 1e-9, 16)
    return [b for lo, hi in zip(e[:-1], e[1:]) if (b := (x >= lo) & (x < hi)).sum() >= nmin]


def rowcorr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def evaluate():
    from scipy.stats import spearmanr
    res = {}
    for name in NAMES:
        t = np.load(OUT / f"{name}_theory.npz")
        g, deg, n_a = t["g"], t["degree"], t["n_a"]
        runs = [split_run(name, s, t) for s in SEEDS]
        K = len(n_a)
        blocks = []
        for a in range(K):
            sel = g == a
            dd = np.concatenate([deg[sel]] * len(runs))
            pn = np.concatenate([r["pn"][sel] for r in runs])
            o2 = np.concatenate([r["o2"][sel] for r in runs])
            tot = np.sqrt(pn**2 + o2)
            ok = np.isfinite(pn)
            dd, pn, o2, tot = dd[ok], pn[ok], o2[ok], tot[ok]
            bb = log_bins(dd, 50)
            med = np.array([np.median(pn[b]) for b in bb])
            scored = len(bb) >= 2
            r1 = bool(scored and np.all(np.abs(med / n_a[a] - 1) <= 0.02) and med.max() - med.min() <= 0.02 * n_a[a])
            rp, ro = float(spearmanr(pn, dd)[0]), float(spearmanr(o2, dd)[0])
            blocks.append({"n_a": float(n_a[a]), "k": [float(np.exp(np.log(dd[b]).mean())) for b in bb],
                           "struct_median": med.tolist(), "total_median": [float(np.median(tot[b])) for b in bb],
                           "o2_median": [float(np.median(o2[b])) for b in bb], "scored": scored, "R1": r1,
                           "spearman_struct": rp, "R2": bool(abs(rp) < 0.1), "spearman_o2": ro, "R3": bool(ro > 0.5),
                           "leak_bound_rel": float(K / D * np.median(o2) / n_a[a] ** 2)})
        # R4: agreement between runs
        order = np.argsort(deg)
        pick = order[np.unique(np.round(np.linspace(0, N - 1, 2000)).astype(int))]
        pick = pick[np.all([np.isfinite(r["pn"][pick]) for r in runs], axis=0)]
        xs, xo = [], []
        for r in runs:
            Up, Vf = r["U"][pick], np.nan_to_num(r["V"])
            Ps = r["Qs"] @ r["Qs"].T
            xs.append((Up @ Ps) @ Vf.T)
            xo.append((Up - Up @ Ps) @ Vf.T)
        rng = np.random.default_rng(1)
        h = rng.standard_normal((len(pick), 3)) @ rng.standard_normal((3, N))
        h = (h - h.mean(1, keepdims=True)) / h.std(1, keepdims=True)
        h *= np.sqrt(np.mean([x.var(1) for x in xo], axis=0) / 9)[:, None]
        pairs = [(i, j) for i in range(len(runs)) for j in range(i + 1, len(runs))]
        cs = np.mean([rowcorr(xs[i], xs[j]) for i, j in pairs], axis=0)
        co = np.mean([rowcorr(xo[i], xo[j]) for i, j in pairs], axis=0)
        cp = np.mean([rowcorr(xo[i] + h, xo[j] + h) for i, j in pairs], axis=0)
        bb = log_bins(deg[pick], 50)
        agree = {"k": [float(np.exp(np.log(deg[pick][b]).mean())) for b in bb],
                 "structural": [float(np.mean(cs[b])) for b in bb], "remainder": [float(np.mean(co[b])) for b in bb],
                 "planted": [float(np.mean(cp[b])) for b in bb]}
        agree["R4"] = bool(min(agree["structural"]) >= 0.95 and max(agree["remainder"]) <= 0.02 and min(agree["planted"]) >= 0.05)
        res[name] = {"blocks": blocks, "agreement": agree}
        sc = [b for b in blocks if b["scored"]]
        print(name, "R1", all(b["R1"] for b in sc), "R2", all(b["R2"] for b in sc), "R3", all(b["R3"] for b in sc),
              "R4", agree["R4"], f"({len(sc)}/{K} blocks scored)", flush=True)
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "theory":
        theory()
    elif st == "eval":
        evaluate()
    elif st == "corpus":
        corpus(sys.argv[2], int(sys.argv[3]))
    elif st == "check":
        check(sys.argv[2])
    elif st == "train":
        train(sys.argv[2], int(sys.argv[3]))
