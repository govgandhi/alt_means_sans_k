"""Core-periphery step 2: Gensim training on the precheck graph, compared with the optimum.

Input:  results/core_periphery/graph.npz, target.npz (precheck.py), opt_d100_s0.npz (optimum.py).
Train:  Gensim defaults (d = 100, W = 5, shrinking window, 5 negatives, exponent 0.75, sample 1e-3,
        min_count 5, 5 epochs, alpha 0.025 -> 0.0001), one corpus of 10 walks x 80 tokens per node,
        uniform starts, seeds 0-4 (as blog.stage_train, mode normal).
Norm:   ||u_i|| in the balanced gauge (blog.balanced).
Rule P3 (written before running): in every seed, the median trained norm falls strictly with m.
Also reported: trained / optimal norm per group (median over probes, per seed).

Run:  .venv/bin/python scripts/core_periphery/train.py
Out:  results/core_periphery/train_s{s}.npz, train.json (figure: figure.py)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/sampled_target"))
from blog import R, balanced, blas_ok, gensim_model, keys, walks  # noqa: E402

OUT = ROOT / "results/core_periphery" / os.environ.get("CP_VARIANT", "")
SEEDS = range(5)


def main() -> None:
    err = blas_ok()
    A = sp.csr_array(sp.load_npz(OUT / "graph.npz"))
    z = np.load(OUT / "target.npz")
    m_of, probes = z["m"], z["probes"]
    M_LIST = sorted(set(m_of.tolist()))
    n, K = A.shape[0], keys(A.shape[0])
    o = np.load(OUT / "opt_d100_s0.npz")
    opt = np.linalg.norm(o["U"], axis=1)
    res = dict(blas_err=err, seeds={})
    trained = {}
    for s in SEEDS:
        m = gensim_model("defaults", s, A, alpha=0.025, min_alpha=0.0001)
        m.train(K[walks(A, np.random.default_rng([s, 0]))].tolist(), total_examples=n * R, epochs=5)
        U, V = np.zeros((n, 100)), np.zeros((n, 100))
        for key, i in m.wv.key_to_index.items():
            U[int(key)], V[int(key)] = m.wv.vectors[i], m.syn1neg[i]
        np.savez(OUT / f"train_s{s}.npz", U=U, V=V)
        trained[s] = balanced(U, V)
        meds = [float(np.median(trained[s][probes[m_of == mm]])) for mm in M_LIST]
        ratio = [float(np.median(trained[s][probes[m_of == mm]] / opt[probes[m_of == mm]])) for mm in M_LIST]
        res["seeds"][s] = dict(median=dict(zip(map(str, M_LIST), meds)), trained_over_opt=dict(zip(map(str, M_LIST), ratio)),
                               monotone=bool(np.all(np.diff(meds) < 0)))
        print(f"seed {s}: medians {np.round(meds, 3)}  trained/opt {np.round(ratio, 3)}", flush=True)
    res["P3_passed"] = all(v["monotone"] for v in res["seeds"].values())
    (OUT / "train.json").write_text(json.dumps(res, indent=1))
    print(f"P3 {'PASS' if res['P3_passed'] else 'FAIL'}")



if __name__ == "__main__":
    main()
