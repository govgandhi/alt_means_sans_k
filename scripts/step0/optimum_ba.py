"""Exact optimum of Gensim's expected loss on the Fig. 1(d) process, per node, next to Qiu et al.'s.

Process (ba_corpus.py): every token is an independent draw from pi = degree share. Gensim's
expected pair counts for it follow from target.py's derivation with independent tokens:
subsampling keeps a token of node j with probability kappa_j, and kept tokens are again
independent draws, from pi'_j = pi_j kappa_j / sum(pi kappa). A neighbour slot of a kept token,
given it is kept, holds j with probability pi'_j whatever the window, shrinking or sentence
boundary, so J_ij = C pi'_i pi'_j (C = expected number of kept pairs). Negatives skip a draw
equal to the target: N_ij = k q_j (M_i - J_ij) = k q_j C pi'_i (1 - pi'_j). Each entry's loss
J (-log s(y)) + N (-log s(-y)) with Gensim's table sigmoid y = 0.996 x - 0.030 (target.py) is
minimal at
    x_ij = (log(pi'_j / (k q_j (1 - pi'_j))) + 0.030) / 0.996,
the same for every row i: the score matrix is 1 a^T, rank one, reachable at any dimension, so
the rank-d optimum equals it. q and kappa are read from Gensim's own tables (cum_table slot
widths, sample_int) after build_vocab on each seed's corpus with each setting.

Lines written per setting and seed (balanced-gauge centre norms, per node, Gensim's kept nodes):
  gensim : the optimum above.
  qiu    : Qiu et al. (2018): x_ij = -log k for every pair, i.e. negatives in proportion to
           frequency, no subsampling, no skip, no table, full rank; flat at sqrt(log k).
  step0  : theory.py's earlier line (formula keep rule, q = count^exponent, no table), for comparison.
Check: Monte Carlo pair counts of an independent-token corpus with subsampling and a shrinking
window (sentences of 80, N = 40) against C pi' pi'^T.
Inputs: data/derived/step0/ba_walks_s*.npz. Output: results/step0/optimum_ba.json.
Run: python scripts/step0/optimum_ba.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/step0"))
from simulate_norm_frequency import balanced_left_norm  # noqa: E402
from theory import scores as step0_scores  # noqa: E402
from train import COLUMNS, Walks  # noqa: E402

K = 5
TABLE_SLOPE, TABLE_SHIFT = 0.996, 0.030


def gensim_tables(model, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    cum = model.cum_table.astype(np.int64)
    slots = np.diff(np.concatenate([[-1], cum[:-1], [cum[-1] - 1]]))  # bisect_left widths
    order = [model.wv.key_to_index[t] for t in keys]
    kappa = np.array([(int(model.wv.get_vecattr(t, "sample_int")) + 1) / 2**32 for t in keys])
    return slots[order] / cum[-1], np.minimum(kappa, 1.0)


def optimum(pi: np.ndarray, q: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    kept = pi * kappa / (pi * kappa).sum()
    return (np.log(kept / (K * q * (1 - kept))) + TABLE_SHIFT) / TABLE_SLOPE


def mc_check(rng: np.random.Generator, n: int = 40, sentences: int = 200_000, length: int = 80,
             window: int = 5) -> dict:
    pi = rng.pareto(1.5, n) + 1
    pi /= pi.sum()
    kappa = np.minimum(1, 0.5 / (n * pi))  # about half the nodes subsampled
    J = np.zeros((n, n))
    tok = rng.choice(n, size=(sentences, length), p=pi)
    keep = rng.random(tok.shape) < kappa[tok]
    rows = [s[k] for s, k in zip(tok, keep)]
    for s in rows:
        b = rng.integers(0, window, len(s))
        for r in range(1, window + 1):
            use = np.flatnonzero(window - b[: len(s) - r] >= r)  # center at t, context at t + r
            np.add.at(J, (s[use + r], s[use]), 1)
            use = np.flatnonzero(window - b[r:] >= r) + r  # center at t, context at t - r
            np.add.at(J, (s[use - r], s[use]), 1)
    kept = pi * kappa / (pi * kappa).sum()
    pred = J.sum() * np.outer(kept, kept)
    z = (J - pred) / np.sqrt(pred)
    return {"subsampled_nodes": int((kappa < 1).sum()),
            "rms_z": float(np.sqrt((z**2).mean())),  # ~1 up to Poisson noise (pairs share tokens, so a bit more)
            "max_row_total_error": float(np.abs(J.sum(1) / pred.sum(1) - 1).max())}


def main() -> None:
    out = {"corpus": "ba", "k": K, "qiu_level": float(np.sqrt(np.log(K))), "settings": {}}
    for column in ("A", "B", "SW"):
        s = COLUMNS[column]
        runs = []
        for path in sorted((ROOT / "data/derived/step0").glob("ba_walks_s*.npz")):
            z = np.load(path)
            seed = int(path.stem.split("_s")[1])
            names = np.array([f"n{i}" for i in range(len(z["strength"]))], dtype=object)
            model = Word2Vec(sg=1, hs=0, negative=K, workers=1, seed=seed,
                             **{k: s[k] for k in ("vector_size", "window", "ns_exponent", "sample", "min_count")})
            model.build_vocab(Walks(z["walks"], names))
            keys = list(model.wv.index_to_key)
            idx = np.array([int(t[1:]) for t in keys])
            degree = z["strength"][idx]
            counts = np.array([model.wv.get_vecattr(t, "count") for t in keys], dtype=float)
            q, kappa = gensim_tables(model, keys)
            a = optimum(degree / z["strength"].sum(), q, kappa)
            lines = {
                "gensim": a,
                "qiu": np.full(len(a), -np.log(K)),
                "step0": step0_scores(counts, s["sample"], s["ns_exponent"]),
            }
            norms = {name: balanced_left_norm(np.ones((len(v), 1)), v[:, None]) for name, v in lines.items()}
            runs.append({
                "seed": seed, "nodes": len(keys), "nodes_total": len(z["strength"]),
                "degree": degree.tolist(),
                "norm": {name: v.tolist() for name, v in norms.items()},
                "level": {name: float(np.mean(v)) for name, v in norms.items()},
                "norm_spread_over_nodes": {name: float(np.ptp(v)) for name, v in norms.items()},
                "score_range_gensim": [float(a.min()), float(a.max())],
                "kappa_min": float(kappa.min()),
            })
            print(column, seed, {n: round(v, 4) for n, v in runs[-1]["level"].items()}, flush=True)
        out["settings"][column] = {
            "runs": runs,
            "level_mean": {n: float(np.mean([r["level"][n] for r in runs])) for n in lines},
        }
    out["mc_check"] = mc_check(np.random.default_rng(0))
    print("MC check:", out["mc_check"])
    path = ROOT / "results/step0/optimum_ba.json"
    path.write_text(json.dumps(out))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
