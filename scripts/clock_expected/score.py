"""Score the equal-clock test (analysis/clock_expected_protocol.md: v1 rules R0-R2, v2 rules R0', R3, R4).

Per run: shortfall s = 1 - trained balanced norm / optimal norm; per degree bin (4 log bins per decade on the shared
degree range, >= 30 nodes in every run): median s.
Input: results/clock_expected/{A..E}.npz (scripts/clock_expected/run.py).
Output: results/clock_expected/verdict.json, curves.png
v2 clocks: Gensim's tables rebuilt exactly as run.py builds the vocabulary (same seed corpus), mapped to nodes
by the ids in RUN_vectors.npz.
Run: .venv/bin/python -I scripts/clock_expected/score.py
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper_figs"))
import matplotlib.pyplot as plt  # noqa: E402
from style import COLUMN, NETWORK_COLORS, NETWORK_MARKERS, OPTIMUM, panel, setup  # noqa: E402

IN = ROOT / "results/clock_expected"
RUNS = {"A": "defaults", "B": "10 epochs", "C": "20 walks per node", "D": "step doubled", "E": "k = 10"}
TOL, MIN_NODES = 0.05, 30


def tables(walks: int) -> dict[int, tuple[float, float]]:
    """Node id -> (kept-token probability p, negative-sampling probability q), as in run.py's vocabulary."""
    from gensim.models import Word2Vec
    sys.path.insert(0, str(ROOT / "scripts/sampled_target"))
    import blog

    k = np.asarray(blog.graph().sum(1)).ravel()
    n = len(k)
    pi = k / k.sum()
    keys = np.array([str(i) for i in range(n)], dtype=object)
    m = Word2Vec(sg=1, hs=0, workers=1, seed=0, vector_size=100, window=5, shrink_windows=True, ns_exponent=0.75,
                 sample=1e-3, min_count=5, negative=5)
    m.build_vocab(keys[np.random.default_rng([12345]).choice(n, size=(walks * n, 80), p=pi)].tolist())
    kept = [str(i) for i in range(n) if str(i) in m.wv.key_to_index]
    idx = np.array([m.wv.key_to_index[x] for x in kept])
    cum = m.cum_table.astype(np.int64)
    q = (np.diff(np.concatenate([[-1], cum[:-1], [cum[-1] - 1]])) / cum[-1])[idx]
    kappa = np.minimum([(int(m.wv.get_vecattr(x, "sample_int")) + 1) / 2**32 for x in kept], 1.0)
    pk = pi[[int(x) for x in kept]] * kappa
    pk = pk / pk.sum()
    return {int(x): (pk[j], q[j]) for j, x in enumerate(kept)}


def binned_log(t: np.ndarray, s: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.digitize(t, edges)
    keep = [b for b in np.unique(idx) if (idx == b).sum() >= MIN_NODES]
    return np.array([np.median(np.log(t[idx == b])) for b in keep]), np.array([np.median(s[idx == b]) for b in keep])


def main() -> None:
    data = {r: np.load(IN / f"{r}.npz") for r in RUNS}
    kmax = min(d["degree"].max() for d in data.values())
    edges = 10 ** np.arange(0, np.ceil(np.log10(kmax) * 4) / 4 + 0.25, 0.25)
    curves, counts = {}, {}
    for r, d in data.items():
        s = 1 - d["trained"] / float(d["optimal"])
        idx = np.digitize(d["degree"], edges)
        curves[r] = {b: float(np.median(s[idx == b])) for b in np.unique(idx)}
        counts[r] = {b: int((idx == b).sum()) for b in np.unique(idx)}
    bins = sorted(b for b in curves["A"] if all(counts[r].get(b, 0) >= MIN_NODES for r in RUNS))
    deg = {b: float(np.sqrt(edges[b - 1] * edges[min(b, len(edges) - 1)])) for b in bins}
    S = {r: np.array([curves[r][b] for b in bins]) for r in RUNS}

    v = {"bins_degree": [deg[b] for b in bins], "curves": {r: S[r].tolist() for r in RUNS},
         "optimal_norm": {r: float(data[r]["optimal"]) for r in RUNS},
         "train_s": {r: float(data[r]["train_s"]) for r in RUNS}}
    v["R0"] = {"lowest_bin_s_A": float(S["A"][0]), "pass": bool(S["A"][0] >= 0.05)}
    gaps = {f"{x}-{y}": float(np.max(np.abs(S[x] - S[y]))) for x, y in combinations("BCD", 2)}
    worst = max(gaps, key=gaps.get)
    x, y = worst.split("-")
    v["R1"] = {"max_pairwise": gaps, "worst_pair": worst, "worst_bin_degree": deg[bins[int(np.argmax(np.abs(S[x] - S[y])))]],
               "pass": bool(max(gaps.values()) <= TOL)}
    if v["R1"]["pass"]:
        dEA = float(np.max(np.abs(S["E"] - S["A"])))
        if dEA <= TOL:
            verdict = "tau1 (E = A)"
        elif S["E"][0] < S["A"][0] - TOL:
            verdict = "tau2 (negative-sample updates count)"
        else:
            verdict = "unresolved"
        v["R2"] = {"max_abs_E_minus_A": dEA, "lowest_bin_E_minus_A": float(S["E"][0] - S["A"][0]), "verdict": verdict}
    else:
        v["R2"] = "not scored (R1 failed)"

    # ---- v2: R0', R3 (tau1), R4 (tau2); tau from run A's tables (walks = 10), by node id
    v["R0prime"] = {"A_two_lowest": S["A"][:2].tolist(), "B_two_lowest": S["B"][:2].tolist(),
                    "pass": bool(min(S["A"][:2].min(), S["B"][:2].min()) >= 0.05)}
    TA = tables(10)
    v2r = {}
    for name, tau in (("tau1", lambda p, q: p), ("tau2", lambda p, q: 2 * p + 5 * q)):
        def node_tau(r):
            ids = np.load(IN / f"{r}_vectors.npz")["ids"]
            sel = np.array([int(i) in TA for i in ids])
            t = np.array([tau(*TA[int(i)]) for i in ids[sel]])
            s_ = (1 - data[r]["trained"] / float(data[r]["optimal"]))[sel]
            return t, s_
        tA, sA = node_tau("A")
        edges_t = 10 ** np.arange(np.floor(np.log10(tA.min()) * 4) / 4, np.ceil(np.log10(2 * tA.max()) * 4) / 4 + 0.25, 0.25)
        xa, ya = binned_log(tA, sA, edges_t)
        out = {}
        for r in "BCD":
            t, sx = node_tau(r)
            xb, yb = binned_log(2 * t, sx, edges_t)
            inside = (xb >= xa.min()) & (xb <= xa.max())
            d = np.abs(yb[inside] - np.interp(xb[inside], xa, ya))
            out[r] = {"max_abs_diff": float(d.max()) if d.size else None, "bins_compared": int(inside.sum())}
        out["pass"] = bool(all(o["max_abs_diff"] is not None and o["max_abs_diff"] <= TOL for o in out.values()))
        v2r[name] = out
    v["R3_tau1"], v["R4_tau2"] = v2r["tau1"], v2r["tau2"]
    if not v["R0prime"]["pass"]:
        v["v2_outcome"] = "void (R0' failed)"
    else:
        v["v2_outcome"] = {(True, False): "tau1", (False, True): "tau2", (True, True): "both pass: indistinguishable",
                           (False, False): "neither clock"}[(v2r["tau1"]["pass"], v2r["tau2"]["pass"])]
    (IN / "verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps({k_: v[k_] for k_ in ("R0", "R1", "R2", "R0prime", "R3_tau1", "R4_tau2", "v2_outcome")}, indent=1))

    setup()
    fig, ax = plt.subplots(figsize=(COLUMN, 2.4), constrained_layout=True)
    for (r, lab), c, m in zip(RUNS.items(), NETWORK_COLORS, NETWORK_MARKERS):
        ax.plot([deg[b] for b in bins], S[r], "-", color=c, marker=m, ms=2.8, lw=1.1, label=f"{r}: {lab}")
    ax.axhline(0, color=OPTIMUM, lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("node degree")
    ax.set_ylabel("shortfall 1 - trained/optimal")
    ax.legend(fontsize=5.8, handlelength=1.6)
    panel(ax, "")
    ax.texts[-1].remove()
    fig.savefig(IN / "curves.png", dpi=300)


if __name__ == "__main__":
    main()
