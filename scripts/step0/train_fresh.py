"""Fig. 1(c) runs with fresh walks every epoch: identical to train.py on the ba corpus, except the corpus is redrawn.

Epoch 0 uses the saved corpus data/derived/step0/ba_walks_s{seed}.npz (the one the existing Fig. 1(c) run reuses
for every epoch); the vocabulary is built from it, as in train.py. Every later epoch e draws a new corpus of the same
shape (10 x N sequences of 80 tokens) from the same process, each token an independent draw in proportion to degree
(ba_corpus.py), with rng [5000 + seed, e]. Settings, seeds and step-size schedule are those of train.py COLUMNS.
Output: results/step0/runs_fresh/ba_{COLUMN}_s{SEED}.npz (same fields as train.py).
Run: .venv/bin/python -I scripts/step0/train_fresh.py COLUMN SEED
"""

import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/step0")]
from gensim.models import Word2Vec  # noqa: E402
from gensim_training import require_blas_within  # noqa: E402  (all Gensim runs on ember since 2026-12-17)
from simulate_norm_frequency import balanced_left_norm  # noqa: E402
from train import COLUMNS  # noqa: E402

DATA, OUT = ROOT / "data/derived/step0", ROOT / "results/step0/runs_fresh"


class FreshWalks:
    """Epoch 0: the saved corpus; epoch e >= 1: a new corpus from the same process."""

    def __init__(self, walks: np.ndarray, p: np.ndarray, names: np.ndarray, seed: int):
        self.walks, self.p, self.names, self.seed, self.epoch = walks, p, names, seed, 0

    def __iter__(self):
        w = self.walks if self.epoch == 0 else np.random.default_rng([5000 + self.seed, self.epoch]).choice(
            len(self.p), size=self.walks.shape, p=self.p)
        if self.epoch > 0:
            w[:, 0] = self.walks[:, 0]  # the saved corpus's starts: every node, 10 times
        self.epoch += 1
        for row in w:
            yield self.names[row].tolist()


def main() -> None:
    column, seed = sys.argv[1], int(sys.argv[2])
    z = np.load(DATA / f"ba_walks_s{seed}.npz")
    strength = z["strength"]
    names = np.array([f"n{i}" for i in range(len(strength))], dtype=object)
    settings = COLUMNS[column] | dict(sg=1, hs=0, alpha=0.025, min_alpha=1e-4, workers=1, seed=seed)
    require_blas_within()
    with threadpool_limits(1):
        model = Word2Vec(**settings)
        model.build_vocab([names[row].tolist() for row in z["walks"]])
        corpus = FreshWalks(z["walks"], strength / strength.sum(), names, seed)
        model.train(corpus, total_examples=model.corpus_count, epochs=model.epochs)
        assert corpus.epoch == model.epochs, (corpus.epoch, model.epochs)
        tokens = list(model.wv.index_to_key)
        center, context = model.wv.vectors.astype(np.float64), model.syn1neg.astype(np.float64)
    counts = np.array([model.wv.get_vecattr(t, "count") for t in tokens])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"ba_{column}_s{seed}.npz", tokens=np.array(tokens), counts=counts,
                        raw_norm=np.linalg.norm(center, axis=1), balanced_norm=balanced_left_norm(center, context),
                        x=strength[[int(t[1:]) for t in tokens]], settings=json.dumps(settings | {"fresh_walks": True}))
    print(f"ba {column} s{seed} fresh: {len(tokens)} tokens kept, {corpus.epoch} corpora", flush=True)


if __name__ == "__main__":
    main()
