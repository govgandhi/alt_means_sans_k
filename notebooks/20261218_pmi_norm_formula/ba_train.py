"""Fig. 1(c) expected-BA run, defaults (train.py column A), seed 0, saving centre and context vectors.

Same corpus, settings and pipeline as scripts/step0/train.py ba A 0; also checks that the model's q, kappa
equal the ones the exact target was built from (results/expected_graph/ba_s0/defaults/setup.npz).
Run from the repo root: .venv/bin/python -I <this> OUT.npz
"""
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/step0"), str(ROOT / "scripts/sampled_target")]
from gensim.models import Word2Vec  # noqa: E402
from gensim_training import require_blas_within  # noqa: E402
from train import COLUMNS, Walks  # noqa: E402
from expected_graph import tables  # noqa: E402

z = np.load(ROOT / "data/derived/step0/ba_walks_s0.npz")
n = len(z["strength"])
names = np.array([f"n{i}" for i in range(n)], dtype=object)
corpus = Walks(z["walks"], names)
settings = COLUMNS["A"] | dict(sg=1, hs=0, alpha=0.025, min_alpha=1e-4, workers=1, seed=0)
print("blas err", require_blas_within())
with threadpool_limits(1):
    model = Word2Vec(**settings)
    model.build_vocab(corpus)
    q, kappa = tables(model, n, lambda key: int(key[1:]))
    s = np.load(ROOT / "results/expected_graph/ba_s0/defaults/setup.npz")
    print("max |q - setup q|", np.abs(q - s["q"]).max(), " max |kappa - setup kappa|", np.abs(kappa - s["kappa"]).max())
    model.train(corpus, total_examples=model.corpus_count, epochs=model.epochs)
idx = [model.wv.key_to_index[f"n{i}"] for i in range(n)]
np.savez(sys.argv[1], U=model.wv.vectors[idx].astype(np.float64), V=model.syn1neg[idx].astype(np.float64),
         degree=z["strength"])
print("saved", sys.argv[1])
