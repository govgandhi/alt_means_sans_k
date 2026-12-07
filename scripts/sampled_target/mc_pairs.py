"""Independent check of the target: brute-force expected loss with an ideal random generator.

For one BlogCatalog setting (blog.py SETTINGS) and the loss check's random frozen vectors: draw
walks and Gensim's per-centre reduced windows with numpy's default_rng, count every positive pair
by Gensim's rules (centre c, context x within c's reduced window, input vector = x), and add each
positive pair's exact expected negative cost k * (G_x - q_c l-(x, c)), with
G_x = sum_j q_j l-(x, j). l+ and l- are Gensim's reported-loss terms (step table, |score| >= 6
skipped, negatives read at -score), as in blog.table_loss. No Gensim code, double precision.
Subsampling and min_count drops are not simulated, so use it only where neither acts (d_nosample).
Compares the mean over corpora with the formula. Output: results/sampled_target/blog/SETTING/mc_pairs.json
Run: .venv-toy/bin/python -I scripts/sampled_target/mc_pairs.py SETTING [N_CORPORA]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blog  # noqa: E402

setting = sys.argv[1]
n_corpora = int(sys.argv[2]) if len(sys.argv) > 2 else 100
cfg = blog.SETTINGS[setting]
assert cfg["sample"] == 0 and cfg["min_count"] <= 10, "subsampling and dropped nodes are not simulated here"
W, shrink = cfg["window"], cfg["shrink_windows"]
o = blog.out(setting)
z = np.load(o / "setup.npz")
q = z["q"]
A = blog.graph()
n = A.shape[0]
J, Nn = blog.load_target(setting)
U, V = blog.check_sets(setting, n)["random"]
formula = blog.table_loss(J, Nn, U, V)
x = (U.astype(np.float32) @ V.astype(np.float32).T)
tab = np.log(1 / (1 + np.exp(-((np.arange(1000) / 1000 * 2 - 1) * 6)))).astype(np.float64)
inside = np.abs(x) < 6
lpos = np.where(inside, -tab[np.clip(((x + 6) * 83).astype(np.int64), 0, 999)], 0.0)
lneg = np.where(inside, -tab[np.clip(((-x + 6) * 83).astype(np.int64), 0, 999)], 0.0)
del x, inside
G = lneg @ q  # expected cost of one negative draw for input x
K = blog.NEG
pair_cost = lpos + K * (G[:, None] - q[None, :] * lneg)  # [input x, centre c]
del lpos, lneg

totals = []
for c in range(n_corpora):
    rng = np.random.default_rng([555, c])
    w = blog.walks(A, rng)
    L = w.shape[1]
    b = rng.integers(0, W, size=w.shape) if shrink else np.zeros(w.shape, dtype=np.int64)
    eff = W - b  # each centre's reduced window
    tot = 0.0
    for r in range(1, W + 1):
        a, bb = w[:, :L - r], w[:, r:]
        # centre at the earlier position, context r later; and the reverse
        m1 = eff[:, :L - r] >= r
        m2 = eff[:, r:] >= r
        tot += pair_cost[bb[m1], a[m1]].sum() + pair_cost[a[m2], bb[m2]].sum()
    totals.append(tot)
    print(f"corpus {c}: {tot:.1f}", flush=True)
t = np.array(totals)
se = t.std(ddof=1) / np.sqrt(len(t))
res = dict(setting=setting, corpora=len(t), formula=formula, mc_mean=float(t.mean()), mc_se=float(se),
           rel_diff=float(formula / t.mean() - 1), diff_in_se=float((formula - t.mean()) / se))
(o / "mc_pairs.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
