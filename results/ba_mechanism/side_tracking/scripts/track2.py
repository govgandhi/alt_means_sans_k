"""Track every node's norm through Gensim training (Fig. 1(d) corpus, seed 0, setting A).
Trains in 10 chunks per epoch with explicit start/end alpha reproducing Gensim's linear decay;
after each chunk records balanced norm, parallel (leading balanced direction) and flat parts.
Run: .venv/bin/python -I track2.py ALPHA OUT.npz EPOCHS (also records context flat-field size)"""
import sys; from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
R = Path("/Users/fjb5wj/Documents/alt_means_sans_k"); sys.path.insert(0, str(R / "scripts"))
from gensim.models import Word2Vec
alpha0, out, E = float(sys.argv[1]), sys.argv[2], int(sys.argv[3])
CH, MIN = 10, 1e-4
z = np.load(R / "data/derived/step0/ba_walks_s0.npz"); walks, deg = z["walks"], z["strength"]
names = np.array([f"n{i}" for i in range(len(deg))], dtype=object)
sents = [names[r].tolist() for r in walks]
m = Word2Vec(vector_size=100, window=5, shrink_windows=True, negative=5, ns_exponent=0.75, sample=1e-3,
             min_count=5, sg=1, hs=0, alpha=alpha0, min_alpha=MIN, workers=1, seed=0)
m.build_vocab(sents)
ids = np.array([int(t[1:]) for t in m.wv.index_to_key]); k = deg[ids]
chunks = np.array_split(np.arange(len(sents)), CH); total = E * CH
def split(U, V):
    qu, ru = np.linalg.qr(U); qv, rv = np.linalg.qr(V)
    A, s, Bt = np.linalg.svd(ru @ rv.T); Ub = qu @ A * np.sqrt(s); Vb = qv @ Bt.T * np.sqrt(s)
    global vflat; vflat = float((Vb[:, 1:] ** 2).sum())
    return np.linalg.norm(Ub, axis=1), np.abs(Ub[:, 0]), np.linalg.norm(Ub[:, 1:], axis=1)
snaps = []
with threadpool_limits(1):
    step = 0
    for e in range(E):
        for c in chunks:
            a = alpha0 - (alpha0 - MIN) * step / total; b = alpha0 - (alpha0 - MIN) * (step + 1) / total
            part = [sents[i] for i in c]
            m.train(part, total_examples=len(part), epochs=1, start_alpha=a, end_alpha=b)
            step += 1
            tot, par, flat = split(m.wv.vectors.astype(float), m.syn1neg.astype(float))
            snaps.append((step / total, tot, par, flat, vflat)); print(step, flush=True)
np.savez(out, k=k, frac=[s[0] for s in snaps], tot=np.array([s[1] for s in snaps]),
         par=np.array([s[2] for s in snaps]), flat=np.array([s[3] for s in snaps]), vflat=np.array([s[4] for s in snaps]))
