"""Link prediction (PLAN 5.3, task 1): AUC-ROC of trained and optimal vectors on held-out edges, and Plot 2.

Inputs per split S of NAME (results/linkpred_pilot/NAME/splitS/): test_pairs.npz and graph.npz (split.py or
blog_1202.py), defaults/normal_s{0..4}.npz (blog.py train, Gensim defaults), defaults/opt_s*.npz (blog.py optimum,
every start present).
Scores of pair (i, j), each computed for the trained and the optimal vectors:
  u.v     the model's own score (u_i.v_j + u_j.v_i)/2, gauge-free;
  cosine  cosine of the balanced center vectors (U U^T = V V^T gauge), i.e. u.v with the balanced norms removed.
Baselines on the training graph: preferential attachment k_i k_j, common neighbours (A^2)_ij.
AUC = Mann-Whitney statistic (ties count one half).
Outputs: splitS/scores.npz (every score of every test pair), NAME/auc.json (AUCs; start gap = largest relative
difference between optimum starts in degree-bin medians of balanced norms, against start 0), NAME/auc.png (Plot 2).
Run: python scripts/linkpred_pilot/score.py NAME [NAME ...]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(5)
HELD_OUT = {"BlogCatalog-1202": "10%"}


def auc(s: np.ndarray, y: np.ndarray) -> float:
    r = rankdata(s)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pair_score(U: np.ndarray, V: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return ((U[i] * V[j]).sum(1) + (U[j] * V[i]).sum(1)) / 2


def balanced_center(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return qu @ a * np.sqrt(s)


def cosine(X: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-300)
    return (Xn[i] * Xn[j]).sum(1)


def start_gap(opts: list[np.ndarray], k: np.ndarray) -> float:
    e = 10 ** np.arange(np.floor(np.log10(k.min()) * 4) / 4, np.log10(k.max()) + 0.25, 0.25)
    idx = np.digitize(k, e)
    bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
    m = np.array([[np.median(np.linalg.norm(U, axis=1)[idx == b]) for b in bins] for U in opts])
    return float(np.abs(m[1:] / m[0] - 1).max())


def score_split(d: Path) -> dict:
    t = np.load(d / "test_pairs.npz")
    i, j, y = t["src"], t["trg"], t["y"]
    A = sp.csr_array(sp.load_npz(d / "graph.npz"))
    k = np.asarray(A.sum(1)).ravel()
    s = {"PA": k[i] * k[j], "CN": np.asarray((A[i] * A[j]).sum(1)).ravel()}
    dropped = {}
    for sd in SEEDS:
        z = np.load(d / f"defaults/normal_s{sd}.npz")
        dropped[sd] = int((np.abs(z["U"]).sum(1) == 0).sum())
        s[f"trained_s{sd}"] = pair_score(z["U"], z["V"], i, j)
        s[f"trained_cos_s{sd}"] = cosine(balanced_center(z["U"], z["V"]), i, j)
    opts = []
    for f in sorted((d / "defaults").glob("opt_s*.npz")):
        z, st = np.load(f), f.stem.split("_s")[1]
        opts.append(z["U"])
        s[f"optimum_s{st}"] = pair_score(z["U"], z["V"], i, j)
        s[f"optimum_cos_s{st}"] = cosine(balanced_center(z["U"], z["V"]), i, j)
    np.savez(d / "scores.npz", src=i, trg=j, y=y, **s)
    return dict(auc={m: auc(v, y) for m, v in s.items()}, optimum_starts=len(opts),
                optimum_start_gap=start_gap(opts, k), nodes_dropped_by_min_count=dropped)


def main(names: list[str]) -> None:
    for name in names:
        base = ROOT / f"results/linkpred_pilot/{name}"
        splits = sorted(p for p in base.glob("split*") if (p / "defaults/opt_s1.npz").exists())
        res = {p.name: score_split(p) for p in splits}
        json.dump(res, open(base / "auc.json", "w"), indent=1)

        # columns: u.v (trained, optimum), cosine (trained, optimum); one colour per split, a line joins a split's
        # seed mean to its optimum (start 0)
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        for c, (sp_name, r) in enumerate(res.items()):
            a, dx = r["auc"], (c - 1) * 0.06
            for x0, tr_key, op_key in ((0, "trained_s", "optimum_s0"), (2, "trained_cos_s", "optimum_cos_s0")):
                tr = [a[f"{tr_key}{sd}"] for sd in SEEDS]
                ax.plot(np.full(5, x0 + dx), tr, "o", color=f"C{c}", ms=3.5, alpha=0.7,
                        label=sp_name if x0 == 0 else None)
                ax.plot([x0 + dx, x0 + 1 + dx], [np.mean(tr), a[op_key]], "-", color=f"C{c}", lw=0.8)
                ax.plot(x0 + 1 + dx, a[op_key], "s", color=f"C{c}", ms=4.5)
            tr, tc = ([a[f"{p}{sd}"] for sd in SEEDS] for p in ("trained_s", "trained_cos_s"))
            print(f"{name} {sp_name}: u.v trained {np.mean(tr):.4f} (sd {np.std(tr, ddof=1):.4f}) optimum "
                  f"{a['optimum_s0']:.4f} | cosine trained {np.mean(tc):.4f} (sd {np.std(tc, ddof=1):.4f}) optimum "
                  f"{a['optimum_cos_s0']:.4f} | PA {a['PA']:.4f} CN {a['CN']:.4f} | "
                  f"{r['optimum_starts']} starts, gap {r['optimum_start_gap']:.4f}", flush=True)
        pa, cn = (np.mean([r["auc"][m] for r in res.values()]) for m in ("PA", "CN"))
        for v, lab, ls in ((pa, "preferential attachment", "--"), (cn, "common neighbours", ":"), (0.5, "random", "-")):
            ax.axhline(v, color="0.4", lw=0.8, ls=ls)
            ax.annotate(f"{lab} {v:.3f}" if v != 0.5 else lab, (3.45, v), ha="right", va="bottom", fontsize=6, color="0.3")
        ax.set_xticks([0, 1, 2, 3], ["Gensim\nu·v", "optimum\nu·v", "Gensim\ncosine", "optimum\ncosine"], fontsize=8)
        ax.axvline(1.5, color="0.85", lw=0.8)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(0.45, 1.0)
        ax.set_ylabel("AUC-ROC (degree-corrected negatives)")
        ax.set_title(f"{name}  ({HELD_OUT.get(name, '25%')} of edges held out; Gensim: 5 seeds per split)", fontsize=7)
        ax.legend(fontsize=6, frameon=False, title="split", title_fontsize=6, loc="upper left")
        fig.tight_layout()
        fig.savefig(base / "auc.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1:])
