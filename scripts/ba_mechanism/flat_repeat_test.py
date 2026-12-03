"""Iteration 2 (analysis/ba_turnover_theory.md): does data repetition create the flat-direction norm?

Trains (if missing) N = 10^4, Gensim defaults A, alpha 0.025, seeds 0-4, at (W, E) = (10, 5)
and (50, 1) on nested Fig. 1(d) corpora, saving full vectors to results/ba_mechanism/vectors/.
Decomposes balanced center vectors as in flat_directions.py and applies the iteration-2 rule.
Usage: flat_repeat_test.py train W E SEED  |  flat_repeat_test.py eval
Output (eval): results/ba_mechanism/flat_repeat_test.{png,json}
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
from flat_directions import VEC, balanced  # noqa: E402
from train_cell import A, NestedWalks  # noqa: E402

CELLS = [(10, 5), (50, 1)]


def path(W, E, seed, alpha=0.025):
    return VEC / f"ba_W{W}_E{E}_s{seed}_alpha{alpha:g}.npz"


def train(W, E, seed, alpha=0.025):
    out = path(W, E, seed, alpha)
    if out.exists():
        return
    from gensim.models import Word2Vec
    from gensim_training import require_correct_blas
    degree = np.load(ROOT / f"data/derived/step0/ba_walks_s{seed}.npz")["strength"]
    corpus = NestedWalks(degree, W, seed)
    require_correct_blas()
    with threadpool_limits(1):
        model = Word2Vec(**(A | {"alpha": alpha}), epochs=E, seed=seed)
        model.build_vocab(corpus)
        model.train(corpus, total_examples=model.corpus_count, epochs=E)
    ids = np.array([int(t[1:]) for t in model.wv.index_to_key])
    VEC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=ids, degree=degree[ids], center=model.wv.vectors, context=model.syn1neg)
    print(f"trained W={W} E={E} seed={seed}", flush=True)


def components(W, E, seed):
    z = np.load(path(W, E, seed))
    Ub = balanced(z["center"].astype(np.float64), z["context"].astype(np.float64))
    return z["degree"], np.abs(Ub[:, 0]), (Ub[:, 1:] ** 2).sum(1)


def evaluate():
    data = {c: [components(*c, s) for s in range(5)] for c in CELLS}
    d0 = np.concatenate([r[0] for r in data[CELLS[0]]])
    edges = [np.log10(10)]
    for f in np.arange(1.125, np.log10(d0.max()) + 0.125, 0.125):
        if ((np.log10(d0) >= edges[-1]) & (np.log10(d0) < f)).sum() >= 100:
            edges.append(f)
    edges[-1] = np.log10(d0.max()) + 1e-9
    res = {}
    for c in CELLS:
        d = np.concatenate([r[0] for r in data[c]])
        p = np.concatenate([r[1] for r in data[c]])
        o2 = np.concatenate([r[2] for r in data[c]])
        sel = [(np.log10(d) >= a) & (np.log10(d) < b) for a, b in zip(edges[:-1], edges[1:])]
        res[c] = dict(k=np.array([np.exp(np.log(d[s]).mean()) for s in sel]),
                      o2=np.array([np.median(o2[s]) for s in sel]), p=np.array([np.median(p[s]) for s in sel]))
    ratio = res[(50, 1)]["o2"] / res[(10, 5)]["o2"]
    pchange = np.abs(res[(50, 1)]["p"] / res[(10, 5)]["p"] - 1)
    h = bool(np.all(ratio <= 0.5) and np.all(pchange < 0.01))
    rival = bool(np.all((ratio >= 0.8) & (ratio <= 1.25)))
    verdict = "PASS (corpus-noise fitting)" if h else "RIVAL (SGD noise)" if rival else "INCONCLUSIVE"
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for c, col in zip(CELLS, ("tab:red", "tab:purple")):
        ax[0].plot(res[c]["k"], res[c]["o2"], "o-", color=col, label=f"W={c[0]}, E={c[1]}")
        ax[1].plot(res[c]["k"], res[c]["p"], "o-", color=col, label=f"W={c[0]}, E={c[1]}")
    ax[0].set(xscale="log", xlabel="degree", ylabel="median o² (flat directions)", title=f"It. 2: {verdict}")
    ax[1].axhline(1.313, color="k", ls=":", label="exact optimum")
    ax[1].set(xscale="log", xlabel="degree", ylabel="median parallel component", title="parallel component")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/flat_repeat_test.png", dpi=130)
    out = {"k": res[CELLS[0]]["k"].tolist(), "o2_ratio": ratio.tolist(), "parallel_change": pchange.tolist(),
           "o2": {f"W{c[0]}_E{c[1]}": res[c]["o2"].tolist() for c in CELLS}, "verdict": verdict}
    (ROOT / "results/ba_mechanism/flat_repeat_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(*map(int, sys.argv[2:5]))
    else:
        evaluate()
