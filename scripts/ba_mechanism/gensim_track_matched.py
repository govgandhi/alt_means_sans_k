"""Matched Gensim reference for the mode-interaction study (analysis/mode_interaction_protocol.md).

Same corpus as toy_sgns.py (BA degrees n, m = 5, seed; W walks of 80 iid tokens, rng 9000 + seed),
Gensim sample = 0, one worker, alpha -> 1e-4 over E epochs, trained in 10 chunks per epoch with
explicit start/end alpha (Gensim's linear decay). After each chunk: balanced flat norms
||U_bal[i, 1:]||^2 for every node.
Run: .venv/bin/python -I scripts/ba_mechanism/gensim_track_matched.py N W E ALPHA
Output: results/ba_mechanism/modes/gensim_track_n{N}_W{W}_E{E}_a{ALPHA}.npz
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gensim.models import Word2Vec  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402
from toy_sgns import K, MIN_ALPHA, degrees, walks  # noqa: E402

CH = 10


def flat2(U, V):
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    Ub = qu @ a * np.sqrt(s)
    return (Ub[:, 1:] ** 2).sum(1)


def main() -> None:
    n, W, E, alpha = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    deg = degrees(n, 0)
    block = walks(deg, W, np.random.default_rng(9000))
    tok = np.bincount(block.ravel(), minlength=n)
    names = np.array([f"n{i}" for i in range(n)], dtype=object)
    sents = [names[r].tolist() for r in block]
    m = Word2Vec(vector_size=100, window=5, shrink_windows=True, negative=K, ns_exponent=0.75, sample=0,
                 min_count=1, sg=1, hs=0, alpha=alpha, min_alpha=MIN_ALPHA, workers=1, seed=0)
    m.build_vocab(sents)
    ids = np.array([int(t[1:]) for t in m.wv.index_to_key])
    chunks = np.array_split(np.arange(len(sents)), CH)
    total, step, frac, o2 = E * CH, 0, [], []
    with threadpool_limits(1):
        for _ in range(E):
            for c in chunks:
                a = alpha - (alpha - MIN_ALPHA) * step / total
                b = alpha - (alpha - MIN_ALPHA) * (step + 1) / total
                part = [sents[i] for i in c]
                m.train(part, total_examples=len(part), epochs=1, start_alpha=a, end_alpha=b)
                step += 1
                f = np.zeros(n)
                f[ids] = flat2(m.wv.vectors.astype(float), m.syn1neg.astype(float))
                frac.append(step / total)
                o2.append(f)
                print(step, flush=True)
    out = ROOT / f"results/ba_mechanism/modes/gensim_track_n{n}_W{W}_E{E}_a{alpha:g}.npz"
    np.savez_compressed(out, degree=deg, tokens=tok, frac=np.array(frac), o2=np.array(o2))
    print("saved", out)


if __name__ == "__main__":
    main()
