"""Negative-sampling exponent test on the expected DCSBM (analysis/dcsbm_exponent_protocol.md).

Same graph and walks as scripts/split/dcsbm.py; only ns_exponent changes (1.0 vs the default 0.75).
Theory: at exponent e the optimum's context side carries (1 - e) log theta_j; centres are degree-free.
Stages:
  theory    exact balanced factors U*, V* for e = 0.75 and 1.0 -> results/split/exponent/theory_e{e}.npz
  train S   Gensim with ns_exponent = 1.0, corpus seed S -> results/split/exponent/vec_e1.0_s{S}.npz
            (e = 0.75 vectors are reused from results/split/dcsbm_vec_s{S}.npz)
  eval      cross-fit alignment, rules R1-R2, figure -> results/split/exponent/eval.{json,png}
Run: .venv/bin/python -I scripts/split/dcsbm_exponent.py STAGE [SEED]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcsbm import DATA, D, K, L, N, NEG, OUT, RHO, WIN, balanced, graph  # noqa: E402

EXP = OUT / "exponent"
EXPONENTS = (0.75, 1.0)
SEEDS = range(5)


def theory_factors(e: float):
    theta, g, B = graph()
    kappa = np.array([theta[g == a].sum() for a in range(K)])
    d = B @ kappa
    T = B * kappa[None, :] / d[:, None]
    Tr = [np.linalg.matrix_power(T, r) for r in range(1, WIN + 1)]
    G = d[:, None] / kappa[None, :] * sum(RHO[r] * (L - (r + 1)) * Tr[r] for r in range(WIN))
    m = G @ kappa
    q = (theta * d[g]) ** e
    q /= q.sum()
    frac = theta[None, :] * G[:, g] / m[:, None]
    R = np.log(frac) - np.log(NEG) - np.log(q)[None, :] - np.log(1 - frac)
    n = np.bincount(g, minlength=K).astype(float)
    Us, S, Vt = np.linalg.svd(np.sqrt(n)[:, None] * R, full_matrices=False)
    C = Us * np.sqrt(S) / np.sqrt(n)[:, None]
    strength = theta * d[g]
    return dict(theta=theta, g=g, Ustar=C[g], Vstar=Vt.T * np.sqrt(S), C=C,
                degree=strength * 10 / strength.mean(), collision=-np.log(1 - frac))


def theory():
    EXP.mkdir(parents=True, exist_ok=True)
    out = {}
    for e in EXPONENTS:
        f = theory_factors(e)
        np.savez_compressed(EXP / f"theory_e{e}.npz", **{k: v for k, v in f.items() if k != "collision"})
        vn, lt = np.linalg.norm(f["Vstar"], axis=1), np.log(f["theta"])
        out[f"e{e}"] = {"centre_norms": np.linalg.norm(f["C"], axis=1).round(4).tolist(),
                        "context_norm_slope_vs_log_theta_by_block": [
                            float(np.polyfit(lt[f["g"] == a], vn[f["g"] == a], 1)[0]) for a in range(K)],
                        "max_collision_term": float(f["collision"].max())}
    (EXP / "theory.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def train(seed: int):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gensim.models import Word2Vec
    from gensim_training import require_correct_blas
    from threadpoolctl import threadpool_limits
    walks = np.load(DATA / f"dcsbm_walks_s{seed}.npz")["walks"]
    names = np.array([f"n{i}" for i in range(N)], dtype=object)
    sents = [names[w].tolist() for w in walks]
    require_correct_blas()
    with threadpool_limits(1):
        m = Word2Vec(vector_size=D, window=WIN, shrink_windows=True, negative=NEG, ns_exponent=1.0, sample=0,
                     min_count=5, sg=1, hs=0, alpha=0.025, min_alpha=1e-4, workers=1, seed=seed, epochs=5)
        m.build_vocab(sents)
        m.train(sents, total_examples=len(sents), epochs=5)
    ids = np.array([int(t[1:]) for t in m.wv.index_to_key])
    np.savez_compressed(EXP / f"vec_e1.0_s{seed}.npz", ids=ids, U=m.wv.vectors, V=m.syn1neg)
    print(f"trained e=1.0 seed {seed}")


def procrustes(A, B):
    P, _, Ot = np.linalg.svd(A.T @ B, full_matrices=False)
    return P @ Ot


def vectors(e, s):
    z = np.load(EXP / f"vec_e1.0_s{s}.npz") if e == 1.0 else np.load(OUT / f"dcsbm_vec_s{s}.npz")
    Ub, Vb = balanced(z["U"].astype(float), z["V"].astype(float))
    return z["ids"], Ub, Vb


def evaluate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    th = {e: np.load(EXP / f"theory_e{e}.npz") for e in EXPONENTS}
    n_a = {e: np.linalg.norm(th[e]["C"], axis=1) for e in EXPONENTS}
    res, recs = {}, {}
    for e in EXPONENTS:
        rows = []
        for s in SEEDS:
            ids, Ub, Vb = vectors(e, s)
            Us, Vs = th[e]["Ustar"][ids], th[e]["Vstar"][ids]
            Ua, Va = Ub @ procrustes(Vb, Vs), Vb @ procrustes(Ub, Us)  # cross-fitted
            rows.append(dict(g=th[e]["g"][ids], lt=np.log(th[e]["theta"][ids]), deg=th[e]["degree"][ids], s=np.full(len(ids), s),
                             Us=Us, Vs=Vs, Ua=Ua, Va=Va, cn=np.linalg.norm(Ua, axis=1), vn=np.linalg.norm(Va, axis=1),
                             cres=(Ub**2).sum(1) - (Ua**2).sum(1), vres=(Vb**2).sum(1) - (Va**2).sum(1)))
        r = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
        recs[e] = r
        other = [x for x in EXPONENTS if x != e][0]
        th_slope = [float(np.polyfit(r["lt"][r["g"] == a], np.linalg.norm(r["Vs"][r["g"] == a], axis=1), 1)[0]) for a in range(K)]
        blocks = []
        for a in range(K):
            m = r["g"] == a
            med = float(np.median(r["cn"][m]))
            slope = float(np.polyfit(r["lt"][m], r["vn"][m], 1)[0])
            seed_slopes = [float(np.polyfit(r["lt"][m & (r["s"] == s)], r["vn"][m & (r["s"] == s)], 1)[0]) for s in SEEDS]
            r1 = abs(med / n_a[e][a] - 1) <= 0.01 and abs(med - n_a[e][a]) < abs(med - n_a[other][a])
            r2 = (abs(slope / th_slope[a] - 1) <= 0.25) if e == 0.75 else abs(slope) <= 0.036
            blocks.append(dict(centre_median=med, n_a_own=float(n_a[e][a]), n_a_other=float(n_a[other][a]), R1=bool(r1),
                               context_slope=slope, context_slope_seed_sd=float(np.std(seed_slopes, ddof=1)),
                               theory_slope=th_slope[a], R2=bool(r2)))
        res[f"e{e}"] = dict(blocks=blocks, R1=all(b["R1"] for b in blocks), R2=all(b["R2"] for b in blocks))
    (EXP / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    hb = dict(gridsize=70, cmap="viridis", norm=LogNorm(), mincnt=1)
    fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))
    for i, e in enumerate(EXPONENTS):
        r, v = recs[e], res[f"e{e}"]
        A = ax[i, 0]
        A.hexbin(r["Us"].ravel(), r["Ua"].ravel(), **hb)
        lo, hi = r["Us"].min() - .2, r["Us"].max() + .2
        A.plot([lo, hi], [lo, hi], "r--", lw=1)
        A.set(title=f"e={e}: centres per node", xlabel="theory coordinate", ylabel="trained, aligned")
        A = ax[i, 1]
        A.hexbin(r["Vs"].ravel(), r["Va"].ravel(), **hb)
        lo, hi = r["Vs"].min() - .2, r["Vs"].max() + .2
        A.plot([lo, hi], [lo, hi], "r--", lw=1)
        A.set(title=f"e={e}: contexts per node", xlabel="theory coordinate", ylabel="trained, aligned")
        A = ax[i, 2]
        A.hexbin(r["lt"], r["vn"], **hb)
        o = np.argsort(r["lt"])
        for a in range(K):
            m = r["g"][o] == a
            A.plot(r["lt"][o][m], np.linalg.norm(r["Vs"][o][m], axis=1), color=f"C{a}", lw=2, label=f"theory, block {a}")
        A.legend(fontsize=8)
        A.set(title=f"e={e}: context norm vs degree (R2 {'PASS' if v['R2'] else 'FAIL'})", xlabel="log θ", ylabel="aligned context norm")
        A = ax[i, 3]
        e_ = np.r_[np.arange(0, 3.01, 0.25), r["lt"].max() + 1e-9]  # last bin pools the few top hubs
        for key, lab, c in (("cres", "centre residual²", "k"), ("vres", "context residual²", "m")):
            per = np.array([[r[key][(r["s"] == s) & (r["lt"] >= a0) & (r["lt"] <= a1)].mean() for a0, a1 in zip(e_[:-1], e_[1:])] for s in SEEDS])
            x = [(a0 + a1) / 2 for a0, a1 in zip(e_[:-1], e_[1:])]
            A.errorbar(x, per.mean(0), per.std(0, ddof=1) / np.sqrt(len(SEEDS)), color=c, marker="o", ms=3, label=lab)
        A.legend(fontsize=8)
        A.set(title=f"e={e}: residual (not predicted), mean ± s.e. over seeds", xlabel="log θ (bins of 0.25; last pools log θ > 3)", ylabel="residual²")
    fig.suptitle("Expected DCSBM: where degree enters, exponent 0.75 vs 1.0 (5 seeds pooled; cross-fitted alignment)")
    fig.tight_layout()
    fig.savefig(EXP / "eval.png", dpi=110)

    fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))  # Tier 1 figure: theory vs trained only, no residual
    for i, e in enumerate(EXPONENTS):
        r, v = recs[e], res[f"e{e}"]
        for j, (th_, tr_, name) in enumerate((("Us", "Ua", "centre"), ("Vs", "Va", "context"))):
            A = ax[i, j]
            A.hexbin(r[th_].ravel(), r[tr_].ravel(), **hb)
            lo, hi = r[th_].min() - .2, r[th_].max() + .2
            A.plot([lo, hi], [lo, hi], "r--", lw=1, label="trained = theory")
            A.legend(fontsize=8, loc="upper left")
            A.set(title=f"e = {e}: {name} vectors, every node, 3 coords", xlabel="theory coordinate", ylabel="trained coordinate (aligned)")
        for j, (tr_, th_, name, rule) in enumerate((("cn", "Us", "centre", "R1"), ("vn", "Vs", "context", "R2"))):
            A = ax[i, 2 + j]
            A.hexbin(r["lt"], r[tr_], **hb)
            o = np.argsort(r["lt"])
            for a in range(K):
                m = r["g"][o] == a
                A.plot(r["lt"][o][m], np.linalg.norm(r[th_][o][m], axis=1), color=f"C{a}", lw=2, label=f"theory, block {a}")
            A.legend(fontsize=8)
            A.set(title=f"e = {e}: {name} norm vs degree ({rule} {'PASS' if v[rule] else 'FAIL'})", xlabel="log θ (degree parameter)", ylabel=f"{name} norm, theory subspace")
    fig.suptitle("Tier 1, expected DCSBM: exact theory vs trained Gensim, node by node (5 seeds; centres aligned by a rotation fit on contexts, contexts by one fit on centres)")
    fig.tight_layout()
    fig.savefig(EXP / "tier1.png", dpi=110)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "theory":
        theory()
    if stage == "eval":
        evaluate()
    if stage == "train":
        train(int(sys.argv[2]))
