"""Flat-direction decomposition (analysis/ba_turnover_theory.md, "Flat-direction decomposition").

Trains (if missing) N = 10^4, W = 10, E = 5, Gensim defaults A, seed 0 at alpha 0.025 and
0.0125 on the Fig. 1(d) corpus, saving full center and context vectors to
results/ba_mechanism/vectors/. Splits each balanced center vector into the component along
the leading singular direction of U V^T (p) and the rest (o), and applies the pass rule.
Output: results/ba_mechanism/flat_directions.{png,json}
Run: .venv/bin/python -I scripts/ba_mechanism/flat_directions.py
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gensim.models import Word2Vec  # noqa: E402
from gensim_training import require_correct_blas  # noqa: E402
from train_cell import A, NestedWalks  # noqa: E402

OPT = 1.313445833808241  # theory_ba.json, setting A, seed 0
VEC = ROOT / "results/ba_mechanism/vectors"


def train(alpha):
    out = VEC / f"ba_W10_E5_s0_alpha{alpha:g}.npz"
    if out.exists():
        return np.load(out)
    degree = np.load(ROOT / "data/derived/step0/ba_walks_s0.npz")["strength"]
    corpus = NestedWalks(degree, 10, 0)
    require_correct_blas()
    with threadpool_limits(1):
        model = Word2Vec(**(A | {"alpha": alpha}), epochs=5, seed=0)
        model.build_vocab(corpus)
        model.train(corpus, total_examples=model.corpus_count, epochs=5)
    ids = np.array([int(t[1:]) for t in model.wv.index_to_key])
    VEC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=ids, degree=degree[ids], center=model.wv.vectors, context=model.syn1neg)
    return np.load(out)


def balanced(U, V):
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s)


def bins(d):
    fine = np.arange(np.log10(5), np.log10(d.max()) + 0.125, 0.125)
    edges = [fine[0]]
    for f in fine[1:]:
        if ((np.log10(d) >= edges[-1]) & (np.log10(d) < f)).sum() >= 20:
            edges.append(f)
    edges[-1] = np.log10(d.max()) + 1e-9
    return [(np.log10(d) >= a) & (np.log10(d) < b) for a, b in zip(edges[:-1], edges[1:])]


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    report, verdicts = {}, []
    for ax, alpha in zip(axes, (0.025, 0.0125)):
        z = train(alpha)
        Ub = balanced(z["center"].astype(np.float64), z["context"].astype(np.float64))
        d = z["degree"]
        p, o, tot = np.abs(Ub[:, 0]), np.linalg.norm(Ub[:, 1:], axis=1), np.linalg.norm(Ub, axis=1)
        if alpha == 0.025:
            ref = np.load(ROOT / "results/step0/runs/ba_A_s0.npz")["balanced_norm"]
            report["reproduces_fig1_run"] = bool(np.allclose(np.sort(ref), np.sort(tot), rtol=1e-6))
        B = bins(d)
        k = np.array([np.exp(np.log(d[b]).mean()) for b in B])
        mp, mo, mt = (np.array([np.median(v[b]) for b in B]) for v in (p, o, tot))
        a_ok = bool(np.all(np.abs(mp / OPT - 1) <= 0.05))
        b_ok = bool(mp.max() - mp.min() <= 0.05 * OPT)
        verdicts.append(a_ok and b_ok)
        report[str(alpha)] = {"parallel_median_range": [float(mp.min()), float(mp.max())],
                              "orthogonal_median_range": [float(mo.min()), float(mo.max())],
                              "total_median_range": [float(mt.min()), float(mt.max())],
                              "a_pass": a_ok, "b_pass": b_ok,
                              "share_of_norm2_in_orthogonal_median": float(np.median(o**2 / tot**2))}
        ax.plot(k, mt, "o-", color="k", label="total (balanced norm)")
        ax.plot(k, mp, "o-", color="tab:blue", label="parallel to optimum direction")
        ax.plot(k, mo, "o-", color="tab:red", label="orthogonal (flat directions)")
        ax.axhline(OPT, color="tab:blue", ls=":", label=f"exact optimum {OPT:.3f}")
        ax.fill_between(k, 0.95 * OPT, 1.05 * OPT, color="tab:blue", alpha=0.1)
        ax.set(xscale="log", xlabel="degree", title=f"α = {alpha}: (a) {'PASS' if a_ok else 'FAIL'}, (b) {'PASS' if b_ok else 'FAIL'}")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("median norm component (seed 0)")
    ok = all(verdicts)
    fig.suptitle(f"Flat-direction decomposition, N = 10⁴, seed 0: {'PASS' if ok else 'FAIL'}")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/flat_directions.png", dpi=130)
    report["pass"] = ok
    (ROOT / "results/ba_mechanism/flat_directions.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
