"""DCSBM panel of the structure + noise split (analysis/structure_noise_split.md).

Stages (run in order; each writes to results/split/):
  theory      exact optimum X* = Z R, block structural norms n_a and cosines -> dcsbm_theory.npz/json
  corpus S    expected-DCSBM walks for corpus seed S -> data/derived/split/dcsbm_walks_s{S}.npz
  check       block-level lag-pair counts in corpus seed 0 vs the exact formula (sanity of the math)
  train S     Gensim (defaults, sample = 0), saves center/context vectors -> dcsbm_vec_s{S}.npz
  eval        split trained vectors, apply P1-P3, draw the panel -> dcsbm_eval.json/png
Run: .venv/bin/python -I scripts/split/dcsbm.py STAGE [SEED]
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT, DATA = ROOT / "results/split", ROOT / "data/derived/split"
N, K, MU, W, L, D, NEG, WIN = 10_000, 3, 0.2, 10, 80, 100, 5, 5
RHO = np.array([(WIN + 1 - r) / WIN for r in range(1, WIN + 1)])


def graph():
    rng = np.random.default_rng(0)
    theta = (1 - rng.random(N)) ** (-1 / 2.0)  # Pareto, pdf ~ theta^-3 on theta >= 1
    g = np.repeat(np.arange(K), [N - (K - 1) * (N // K)] + [N // K] * (K - 1))
    B = np.full((K, K), MU / (K - 1)) + np.eye(K) * (1 - MU - MU / (K - 1))
    return theta, g, B


def theory():
    theta, g, B = graph()
    kappa = np.array([theta[g == a].sum() for a in range(K)])
    d = B @ kappa
    T = B * kappa[None, :] / d[:, None]
    Tr = [np.linalg.matrix_power(T, r) for r in range(1, WIN + 1)]
    G = d[:, None] / kappa[None, :] * sum(RHO[r] * (L - (r + 1)) * Tr[r] for r in range(WIN))
    m = G @ kappa
    q = (theta * d[g]) ** 0.75
    Q = q.sum()
    q /= Q
    frac = theta[None, :] * G[:, g] / m[:, None]  # J_ij / M_i, depends on (a, j)
    R = np.log(frac) - np.log(NEG) - np.log(q)[None, :] - np.log(1 - frac)
    n = np.bincount(g, minlength=K).astype(float)
    Us, S, _ = np.linalg.svd(np.sqrt(n)[:, None] * R, full_matrices=False)
    C = Us * np.sqrt(S) / np.sqrt(n)[:, None]  # block structural vectors c_a (K x K coordinates)
    norms = np.linalg.norm(C, axis=1)
    cos = (C @ C.T) / np.outer(norms, norms)
    strength = theta * d[g]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "dcsbm_theory.npz", theta=theta, g=g, B=B, T=T, G=G, R=R, q=q, n_a=norms, cos=cos,
                        degree=strength * 10 / strength.mean())
    res = {"n_a": norms.round(4).tolist(), "block_cosines": cos.round(4).tolist(), "T": T.round(4).tolist(),
           "max_collision_term": float(-np.log(1 - frac).max()), "theta_range": [float(theta.min()), float(theta.max())]}
    (OUT / "dcsbm_theory.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def corpus(seed):
    theta, g, B = graph()
    t = np.load(OUT / "dcsbm_theory.npz")
    T = t["T"]
    rng = np.random.default_rng(7000 + seed)
    members = [np.flatnonzero(g == a) for a in range(K)]
    cdf = [np.cumsum(theta[m]) / theta[m].sum() for m in members]
    kappa = np.array([theta[m].sum() for m in members])
    d = B @ kappa
    pblock = kappa * d / (kappa * d).sum()
    nw = W * N
    blk = rng.choice(K, size=nw, p=pblock)
    walks = np.empty((nw, L), dtype=np.int32)
    for step in range(L):
        if step > 0:
            u = rng.random(nw)
            nxt = np.empty(nw, dtype=int)
            for a in range(K):
                s = blk == a
                nxt[s] = np.searchsorted(np.cumsum(T[a]), u[s])
            blk = np.minimum(nxt, K - 1)
        u = rng.random(nw)
        for a in range(K):
            s = blk == a
            walks[s, step] = members[a][np.minimum(np.searchsorted(cdf[a], u[s]), len(members[a]) - 1)]
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"dcsbm_walks_s{seed}.npz", walks=walks)
    print(f"corpus seed {seed}: {walks.size} tokens")


def check():
    t = np.load(OUT / "dcsbm_theory.npz")
    g, G, theta = t["g"], t["G"], t["theta"]
    walks = np.load(DATA / "dcsbm_walks_s0.npz")["walks"]
    emp = np.zeros((K, K))
    for r in range(1, WIN + 1):
        a, b = g[walks[:, :-r]].ravel(), g[walks[:, r:]].ravel()
        emp += RHO[r - 1] * np.bincount(a * K + b, minlength=K * K).reshape(K, K)
    kappa = np.array([theta[g == a].sum() for a in range(K)])
    pred = G * kappa[None, :] * np.array([theta[g == a].sum() for a in range(K)])[:, None]  # sum_ij theta_i theta_j G_ab
    emp, pred = emp / emp.sum(), pred / pred.sum()
    res = {"block_pair_share_empirical": emp.round(4).tolist(), "block_pair_share_exact": pred.round(4).tolist(),
           "max_abs_diff": float(np.abs(emp - pred).max())}
    (OUT / "dcsbm_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def train(seed):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gensim.models import Word2Vec
    from gensim_training import require_correct_blas
    from threadpoolctl import threadpool_limits
    walks = np.load(DATA / f"dcsbm_walks_s{seed}.npz")["walks"]
    names = np.array([f"n{i}" for i in range(N)], dtype=object)
    sents = [names[w].tolist() for w in walks]
    require_correct_blas()
    with threadpool_limits(1):
        m = Word2Vec(vector_size=D, window=WIN, shrink_windows=True, negative=NEG, ns_exponent=0.75, sample=0,
                     min_count=5, sg=1, hs=0, alpha=0.025, min_alpha=1e-4, workers=1, seed=seed, epochs=5)
        m.build_vocab(sents)
        m.train(sents, total_examples=len(sents), epochs=5)
    ids = np.array([int(t[1:]) for t in m.wv.index_to_key])
    np.savez_compressed(OUT / f"dcsbm_vec_s{seed}.npz", ids=ids, U=m.wv.vectors, V=m.syn1neg)
    print(f"trained seed {seed}: {len(ids)} nodes")


def balanced(U, V):
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, bt = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s), qv @ bt.T * np.sqrt(s)


def evaluate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    t = np.load(OUT / "dcsbm_theory.npz")
    g, R, q, n_a, cos_th, deg = t["g"], t["R"], t["q"], t["n_a"], t["cos"], t["degree"]
    recs = []
    for s in range(5):
        z = np.load(OUT / f"dcsbm_vec_s{s}.npz")
        ids = z["ids"]
        Ub, Vb = balanced(z["U"].astype(float), z["V"].astype(float))
        w = np.sqrt(q[ids])[:, None]
        Cfit = np.array([np.linalg.lstsq(Vb * w, R[a, ids] * w[:, 0], rcond=None)[0] for a in range(K)])
        Qs, _ = np.linalg.qr(Cfit.T)
        p = Ub @ Qs
        recs.append(dict(ids=ids, g=g[ids], deg=deg[ids], pn=np.linalg.norm(p, axis=1),
                         o2=(Ub**2).sum(1) - (p**2).sum(1), tot=np.linalg.norm(Ub, axis=1), p=p))
    res, fig = {"n_a_theory": n_a.tolist()}, plt.figure(figsize=(15, 4.8))
    ax1, ax2, ax3 = fig.add_subplot(1, 3, 1), fig.add_subplot(1, 3, 2), fig.add_subplot(1, 3, 3)
    ok1, ok3 = True, True
    cols = ["tab:blue", "tab:orange", "tab:green"]
    for a in range(K):
        dd = np.concatenate([r["deg"][r["g"] == a] for r in recs])
        pn = np.concatenate([r["pn"][r["g"] == a] for r in recs])
        o2 = np.concatenate([r["o2"][r["g"] == a] for r in recs])
        tot = np.concatenate([r["tot"][r["g"] == a] for r in recs])
        e = np.logspace(np.log10(dd.min()), np.log10(dd.max()) + 1e-9, 14)
        bins = [(dd >= lo) & (dd < hi) for lo, hi in zip(e[:-1], e[1:])]
        bins = [b for b in bins if b.sum() >= 20]
        kc = [float(np.exp(np.log(dd[b]).mean())) for b in bins]
        mp = np.array([np.median(pn[b]) for b in bins])
        p1 = bool(np.all(np.abs(mp / n_a[a] - 1) <= 0.05) and (mp.max() - mp.min()) <= 0.05 * n_a[a])
        rp, ro = float(spearmanr(pn, dd)[0]), float(spearmanr(o2, dd)[0])
        p3 = abs(rp) < 0.1 and ro > 0.5
        ok1 &= p1
        ok3 &= p3
        res[f"block{a}"] = {"structural_median_by_bin": mp.round(4).tolist(), "k": [round(x, 1) for x in kc], "P1": p1,
                            "spearman_struct_deg": rp, "spearman_noise_deg": ro, "P3": p3}
        ax1.plot(kc, mp, "o-", color=cols[a], label=f"block {a}: structural ‖p‖")
        ax1.plot(kc, [np.median(tot[b]) for b in bins], "s:", color=cols[a], alpha=0.7)
        ax1.axhline(n_a[a], color=cols[a], ls="--", lw=1)
        ax2.plot(kc, [np.median(o2[b]) for b in bins], "o-", color=cols[a], label=f"block {a}")
    means = np.array([np.concatenate([r["p"][r["g"] == a] for r in recs[:1]]).mean(0) for a in range(K)])
    cos_tr = (means @ means.T) / np.outer(np.linalg.norm(means, axis=1), np.linalg.norm(means, axis=1))
    ok2 = bool(np.all(np.abs(cos_tr - cos_th) <= 0.05))
    res |= {"block_cos_theory": cos_th.round(4).tolist(), "block_cos_trained_seed0": cos_tr.round(4).tolist(),
            "P1": bool(ok1), "P2": ok2, "P3": bool(ok3)}
    im = ax3.imshow(cos_tr - cos_th, cmap="coolwarm", vmin=-0.1, vmax=0.1)
    fig.colorbar(im, ax=ax3, fraction=0.046)
    ax1.set(xscale="log", xlabel="expected degree", ylabel="norm (median)",
            title=f"structural part (solid) vs theory n_a (dashed); total (dotted) — P1 {'PASS' if ok1 else 'FAIL'}")
    ax2.set(xscale="log", yscale="log", xlabel="expected degree", ylabel="noise part o² (median)", title=f"noise part — P3 {'PASS' if ok3 else 'FAIL'}")
    ax3.set(title=f"block cosines: trained − theory — P2 {'PASS' if ok2 else 'FAIL'}", xticks=range(K), yticks=range(K))
    ax1.legend(fontsize=7)
    ax2.legend(fontsize=7)
    fig.suptitle("Expected DCSBM (N = 10⁴, K = 3, μ = 0.2), Gensim defaults with sample = 0, 5 seeds")
    fig.tight_layout()
    fig.savefig(OUT / "dcsbm_eval.png", dpi=125)
    (OUT / "dcsbm_eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1]
    {"theory": theory, "check": check, "eval": evaluate}.get(stage, lambda: None)()
    if stage == "corpus":
        corpus(int(sys.argv[2]))
    if stage == "train":
        train(int(sys.argv[2]))
