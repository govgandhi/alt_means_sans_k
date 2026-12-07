"""BlogCatalog for Plot 2: the 2026-12-02 runs (scripts/sampled_target/linkpred.py) rescored with Aiyappa et al.'s negatives.

The 12-02 splits hold out 10% of edges (not 25%), keep a random spanning tree, and were trained with Gensim defaults
(seeds 0-4) and solved for the optimum (starts 0-2) by the same blog.py stages as the other graphs (its 12-02 copy
differs from today's only by extra settings and the opt-in BLOG_CHUNK path). Only the negatives are new: per split k,
np.random.seed(k), one degree-corrected negative per held-out edge (dclp.NegativeEdgeSampler on the training graph;
rejects training edges, held-out edges, self-pairs, repeats), shuffled as in dclp.link_prediction_dataset.
Input: results/linkpred_pilot/BlogCatalog-1202/src/splitK/ (split.npz, train_graph.npz, defaults/ copied from
ember:/nobackup/gogandhi/linkpred_run/results/sampled_target/linkpred/splitK/).
Output: results/linkpred_pilot/BlogCatalog-1202/splitK/{graph.npz, test_pairs.npz, split.json, defaults -> src}, the
layout score.py reads.
Run: python -I scripts/linkpred_pilot/blog_1202.py
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dclp import NegativeEdgeSampler  # noqa: E402

BASE = Path(__file__).resolve().parents[2] / "results/linkpred_pilot/BlogCatalog-1202"


def main() -> None:
    for k in range(3):
        src, out = BASE / f"src/split{k}", BASE / f"split{k}"
        out.mkdir(exist_ok=True)
        train = sp.csr_matrix(sp.load_npz(src / "train_graph.npz"))
        test = np.load(src / "split.npz")["test"]
        np.random.seed(k)
        sampler = NegativeEdgeSampler()
        sampler.fit(train)
        neg_src, neg_trg = sampler.sampling(size=len(test), test_edges=(test[:, 0], test[:, 1]))
        s = np.concatenate([test[:, 0], neg_src])
        t = np.concatenate([test[:, 1], neg_trg])
        y = np.concatenate([np.ones(len(test), int), np.zeros(len(neg_src), int)])
        order = np.random.permutation(len(s))
        s, t, y = s[order], t[order], y[order]
        shutil.copy(src / "train_graph.npz", out / "graph.npz")
        np.savez(out / "test_pairs.npz", src=s, trg=t, y=y)
        if not (out / "defaults").exists():
            (out / "defaults").symlink_to(Path("../src") / f"split{k}" / "defaults")

        n = train.shape[0]
        key = lambda a, b: np.minimum(a, b) * n + np.maximum(a, b)
        test_keys = set(key(test[:, 0], test[:, 1]).tolist())
        neg = y == 0
        nk = key(s[neg], t[neg])
        info = dict(nodes=n, edges_train=int(train.nnz // 2), test_edges=int(len(test)), test_fraction="10% (12-02 split)",
                    negatives=int(neg.sum()), negatives_filled_by_resampling=int(sampler.n_filled_),
                    negatives_distinct=int(len(np.unique(nk))),
                    negatives_in_train=int((np.asarray(train[s[neg], t[neg]]).ravel() > 0).sum()),
                    negatives_that_are_test_edges=int(sum(x in test_keys for x in nk.tolist())),
                    test_edges_in_train=int((np.asarray(train[test[:, 0], test[:, 1]]).ravel() > 0).sum()),
                    self_pairs=int((s == t).sum()), train_components=int(connected_components(train, directed=False)[0]))
        assert info["negatives_in_train"] == info["negatives_that_are_test_edges"] == info["test_edges_in_train"] == 0, info
        assert info["self_pairs"] == 0 and info["train_components"] == 1, info
        json.dump(info, open(out / "split.json", "w"), indent=1)
        print(k, info, flush=True)


if __name__ == "__main__":
    main()
