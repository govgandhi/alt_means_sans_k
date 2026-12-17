"""R3 check: retrain one committed Fig. 1(c) run (ba A seed 0) with the *stock* Gensim 4.4.0 wheel and compare
with results/step0/runs/ba_A_s0.npz. train.py refuses stock Gensim (require_correct_blas raises: the stock
wheel returns 0.0 for a dot product of exactly -1); the guard is stubbed here to measure what the patch changes.
Run (cwd = mirror2 with data/derived/step0 rebuilt by ba_corpus.py):
  uv run --no-project --python 3.13 --with gensim==4.4.0,networkx,numpy,scipy,threadpoolctl \
      python -I ../checks/retrain_stock_gensim.py COMMITTED_NPZ"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
root = Path.cwd()
sys.path[:0] = [str(root / "scripts"), str(root / "scripts/step0")]
import gensim_training  # noqa: E402
gensim_training.require_correct_blas = lambda: None
import train  # noqa: E402
train.require_correct_blas = lambda: None
committed = sys.argv[1]
sys.argv = ["train.py", "ba", "A", "0", "--data", "data/derived/step0", "--out", "r3_runs"]
train.main()
a, b = np.load("r3_runs/ba_A_s0.npz"), np.load(committed)
same_tokens = (a["tokens"] == b["tokens"]).all()
print("tokens identical:", same_tokens, "| counts identical:", (a["counts"] == b["counts"]).all())
for f in ("raw_norm", "balanced_norm"):
    d = np.abs(a[f] - b[f])
    print(f, "bit-identical:", bool((d == 0).all()), "max |diff|:", float(d.max()), "rel:", float((d / b[f]).max()))
