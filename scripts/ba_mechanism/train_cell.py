"""Train one Gensim cell (W walks per node, E epochs) on the Fig. 1(d) expected BA graph.

Corpus: nested and generated on the fly; a smaller W is a prefix of a larger one.
N = 10,000: degrees from data/derived/step0/ba_walks_s{seed}; token rng 5000 + seed in
chunks of 10*N rows, so W = 10 reproduces the Fig. 1(d) corpus exactly.
Other N: degrees of networkx.barabasi_albert_graph(N, 5, seed) cached in
data/derived/ba_mechanism/; token rng 7000 + seed in chunks of N rows (one walk per node).
Settings: Gensim defaults A of scripts/step0/train.py, with only `epochs` changed.
Output: results/ba_mechanism/runs/ba_W{W}_E{E}_s{seed}.npz for N = 10,000, else
ba_N{N}_W{W}_E{E}_s{seed}.npz (degree, counts, raw_norm, balanced_norm); skipped if present.
Run: .venv/bin/python -I scripts/ba_mechanism/train_cell.py W E SEED [N] [SAMPLE] [ALPHA]
(SAMPLE / ALPHA override Gensim subsampling / starting learning rate; non-default values add
_sample{SAMPLE} / _alpha{ALPHA} to the file name.)
"""

import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from gensim.models import Word2Vec  # noqa: E402
from gensim_training import require_correct_blas  # noqa: E402
from simulate_norm_frequency import balanced_left_norm  # noqa: E402

LENGTH = 80
A = dict(vector_size=100, window=5, shrink_windows=True, negative=5, ns_exponent=0.75,
         sample=1e-3, min_count=5, sg=1, hs=0, alpha=0.025, min_alpha=1e-4, workers=1)


class NestedWalks:
    def __init__(self, degree: np.ndarray, walks: int, seed: int):
        self.n = len(degree)
        self.p, self.walks, self.seed = degree / degree.sum(), walks, seed
        self.chunk, self.base = (10, 5000) if self.n == 10_000 else (1, 7000)
        self.names = np.array([f"n{i}" for i in range(self.n)], dtype=object)

    def __iter__(self):
        rng = np.random.default_rng(self.base + self.seed)
        for _ in range(self.walks // self.chunk):
            for row in rng.choice(self.n, size=(self.chunk * self.n, LENGTH), p=self.p):
                yield self.names[row].tolist()


def main() -> None:
    W, E, seed = map(int, sys.argv[1:4])
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 10_000
    sample = float(sys.argv[5]) if len(sys.argv) > 5 else A["sample"]
    name = f"ba_W{W}_E{E}_s{seed}" if N == 10_000 else f"ba_N{N}_W{W}_E{E}_s{seed}"
    if sample != A["sample"]:
        name += f"_sample{sample:g}"
    alpha = float(sys.argv[6]) if len(sys.argv) > 6 else A["alpha"]
    if alpha != A["alpha"]:
        name += f"_alpha{alpha:g}"
    out = ROOT / f"results/ba_mechanism/runs/{name}.npz"
    if out.exists():
        return
    if N == 10_000:
        degree = np.load(ROOT / f"data/derived/step0/ba_walks_s{seed}.npz")["strength"]
    else:
        cache = ROOT / f"data/derived/ba_mechanism/degrees_N{N}_s{seed}.npy"
        if not cache.exists():
            import networkx as nx
            g = nx.barabasi_albert_graph(N, 5, seed=seed)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, np.array([d for _, d in sorted(g.degree())], dtype=float))
        degree = np.load(cache)
    corpus = NestedWalks(degree, W, seed)
    require_correct_blas()
    with threadpool_limits(1):
        model = Word2Vec(**(A | {"sample": sample, "alpha": alpha}), epochs=E, seed=seed)
        model.build_vocab(corpus)
        model.train(corpus, total_examples=model.corpus_count, epochs=E)
    tokens = list(model.wv.index_to_key)
    ids = np.array([int(t[1:]) for t in tokens])
    center, context = model.wv.vectors.astype(np.float64), model.syn1neg.astype(np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, degree=degree[ids], ids=ids,
                        counts=np.array([model.wv.get_vecattr(t, "count") for t in tokens]),
                        raw_norm=np.linalg.norm(center, axis=1),
                        balanced_norm=balanced_left_norm(center, context))
    print(f"done N={N} W={W} E={E} seed={seed}", flush=True)


if __name__ == "__main__":
    main()
