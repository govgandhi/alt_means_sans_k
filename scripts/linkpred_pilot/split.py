"""Link prediction (PLAN 5.3, task 1): one train/test split of a pilot graph, Aiyappa et al.'s protocol (dclp.py).

Input: results/linkpred_pilot/NAME/graph.npz (largest component, gensim_pilot.py).
Split SPLIT: np.random.seed(SPLIT); 25% of edges held out (never a spanning-tree edge, so the training graph stays
connected); one degree-corrected negative per test edge.
Outputs in results/linkpred_pilot/NAME/splitSPLIT/: graph.npz (training graph; the input of blog.py's stages via
BLOG_GRAPH), test_pairs.npz (src, trg, y: 1 = held-out edge, 0 = negative), split.json (counts and checks).
Run: python -I scripts/linkpred_pilot/split.py NAME SPLIT
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dclp import link_prediction_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main(name: str, split: int) -> None:
    base = ROOT / f"results/linkpred_pilot/{name}"
    A = sp.csr_matrix(sp.load_npz(base / "graph.npz"))
    np.random.seed(split)
    train, src, trg, y, n_filled = link_prediction_dataset(A)
    out = base / f"split{split}"
    out.mkdir(exist_ok=True)
    sp.save_npz(out / "graph.npz", train)
    np.savez(out / "test_pairs.npz", src=src, trg=trg, y=y)

    pos, neg = y == 1, y == 0
    in_train = np.asarray(train[src, trg]).ravel() > 0
    in_full = np.asarray(A[src, trg]).ravel() > 0
    neg_keys = np.minimum(src[neg], trg[neg]) * A.shape[0] + np.maximum(src[neg], trg[neg])
    info = dict(nodes=A.shape[0], edges_full=int(A.nnz // 2), edges_train=int(train.nnz // 2),
                test_edges=int(pos.sum()), negatives=int(neg.sum()), negatives_filled_by_resampling=int(n_filled),
                negatives_distinct=int(len(np.unique(neg_keys))),
                test_edges_in_train=int(in_train[pos].sum()), negatives_in_train=int(in_train[neg].sum()),
                negatives_that_are_edges=int(in_full[neg].sum()), self_pairs=int((src == trg).sum()),
                train_components=int(connected_components(train, directed=False)[0]),
                min_train_degree=int(np.asarray(train.sum(1)).min()))
    assert info["test_edges_in_train"] == info["negatives_that_are_edges"] == info["self_pairs"] == 0, info
    assert info["train_components"] == 1 and info["test_edges"] == int(info["edges_full"] * 0.25), info
    json.dump(info, open(out / "split.json", "w"), indent=1)
    print(name, split, info, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
