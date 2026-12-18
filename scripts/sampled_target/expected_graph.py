"""Optimum of Gensim's expected loss on expected graphs with uniform walk starts (analysis/walk_starts_uniform_spec.md,
Part 2). Replaces the closed form of scripts/step0/optimum_ba.py, which holds only for degree-proportional starts.

Graphs (each step lands on j with probability pi_j = k_j / 2E from any node; 10 walks of 80 tokens from every node):
  ba S     expected graph of networkx BA(10^4, 5, seed S), S = 0..4; corpus data/derived/step0/ba_walks_sS.npz
           (scripts/step0/ba_corpus.py), the corpus train.py reuses; settings defaults, murray, sw (train.py A, B, SW).
  clock K  expected graph of BlogCatalog's degrees (scripts/clock_expected/run.py), defaults, k = K (5 or 10);
           vocab from run.py's own corpus law and seed ([12345]).
Stages:
  setup GRAPH ARG SETTING   .venv   Gensim vocab -> q, kappa (Gensim's tables); exact J, N from
                                    target.expected_counts_rank1; writes setup.npz, target.npy
  then blog.py's solver on the same folder (2 starts; acceptance: degree-bin medians within 0.5%):
    BLOG_OUT=<graph root> BLOG_SEED=S python scripts/sampled_target/blog.py optimum SETTING START
Outputs: results/expected_graph/ba_sS/SETTING/seedS/ (blog.py's layout with BLOG_OUT=results/expected_graph/ba_sS,
BLOG_SEED=S: the corpus of seed S gives the tables), results/expected_graph/clock_kK/defaults/
Run: .venv/bin/python -I scripts/sampled_target/expected_graph.py setup ba 0 defaults
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/sampled_target"))
sys.path.insert(0, str(ROOT / "scripts/step0"))
from target import expected_counts_rank1  # noqa: E402

R, L = 10, 80
COLUMN = {"defaults": "A", "murray": "B", "sw": "SW"}


def tables(model, n: int, index) -> tuple[np.ndarray, np.ndarray]:
    """target.gensim_tables for any key naming: index(key) -> node id."""
    cum = model.cum_table.astype(np.int64)
    slots = np.diff(np.concatenate([[-1], cum[:-1], [cum[-1] - 1]]))
    order = np.array([index(key) for key in model.wv.index_to_key])
    q, kappa = np.zeros(n), np.zeros(n)
    q[order] = slots / cum[-1]
    kappa[order] = [(int(model.wv.get_vecattr(key, "sample_int")) + 1) / 2**32 for key in model.wv.index_to_key]
    return q, np.minimum(kappa, 1.0)


def setup(graph: str, arg: int, setting: str) -> None:
    from gensim.models import Word2Vec

    if graph == "ba":
        from train import COLUMNS, Walks

        cfg = COLUMNS[COLUMN[setting]]
        z = np.load(ROOT / f"data/derived/step0/ba_walks_s{arg}.npz")
        deg = z["strength"].astype(float)
        names = np.array([f"n{i}" for i in range(len(deg))], dtype=object)
        model = Word2Vec(sg=1, hs=0, negative=cfg["negative"], workers=1, seed=arg,
                         **{k: cfg[k] for k in ("vector_size", "window", "ns_exponent", "sample", "min_count")})
        model.build_vocab(Walks(z["walks"], names))
        q, kappa = tables(model, len(deg), lambda key: int(key[1:]))
        k, window, shrink = cfg["negative"], cfg["window"], cfg["shrink_windows"]
        out = ROOT / f"results/expected_graph/ba_s{arg}/{setting}/seed{arg}"
    elif graph == "clock":
        sys.path.insert(0, str(ROOT / "scripts/clock_expected"))
        import blog
        from run import BASE

        assert setting == "defaults"
        deg = np.asarray(blog.graph().sum(1)).ravel()
        n, pi = len(deg), deg / deg.sum()
        keys = np.array([str(i) for i in range(n)], dtype=object)
        w = np.random.default_rng([12345]).choice(n, size=(BASE["walks"] * n, L), p=pi)
        w[:, 0] = np.repeat(np.arange(n), BASE["walks"])  # run.py's corpus law
        cfg = {x: v for x, v in BASE.items() if x not in ("epochs", "walks", "negative")}
        model = Word2Vec(sg=1, hs=0, workers=1, seed=0, negative=arg, **cfg)
        model.build_vocab(keys[w].tolist())
        q, kappa = tables(model, n, int)
        k, window, shrink = arg, BASE["window"], BASE["shrink_windows"]
        out = ROOT / f"results/expected_graph/clock_k{arg}/defaults"
    else:
        raise ValueError(graph)
    J, Nn = expected_counts_rank1(deg, q, kappa, R, L, window, k, shrink)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "setup.npz", degree=deg, q=q, kappa=kappa)
    np.save(out / "target.npy", np.stack([J, Nn]))
    print(f"[setup {graph} {arg} {setting}] {len(deg)} nodes, {int((kappa == 0).sum())} dropped, "
          f"{int(((kappa > 0) & (kappa < 1)).sum())} subsampled, positive pairs {J.sum():.4g} -> {out}", flush=True)


if __name__ == "__main__":
    stage, graph, arg, setting = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    assert stage == "setup"
    setup(graph, arg, setting)
