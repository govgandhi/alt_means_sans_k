"""Equal-clock test (analysis/clock_expected_protocol.md): one Gensim run on the expected graph of BlogCatalog's degrees.

Every token is an independent draw with probability proportional to degree (the expected graph's walk, Sec. III B
of the draft); a new corpus every epoch. Optimum: closed form of Sec. III B from Gensim's own tables at the run's k.
Runs: A defaults; B 10 epochs; C 20 walks per node; D step 0.05 -> 0.0002; E k = 10 (seed 0, one worker).
Output: results/clock_expected/RUN.npz (degree, trained balanced norm, optimal norm, settings, train time)
Run: .venv/bin/python -I scripts/clock_expected/run.py RUN
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/sampled_target"))
import blog  # noqa: E402

OUT = ROOT / "results/clock_expected"
L, SEED = 80, 0
BASE = dict(vector_size=100, window=5, shrink_windows=True, ns_exponent=0.75, sample=1e-3, min_count=5,
            negative=5, epochs=5, alpha=0.025, min_alpha=0.0001, walks=10)
RUNS = {"A": {}, "B": {"epochs": 10}, "C": {"walks": 20}, "D": {"alpha": 0.05, "min_alpha": 0.0002},
        "E": {"negative": 10},
        "F": {"epochs": 20}, "G": {"walks": 40}, "H": {"alpha": 0.0125, "min_alpha": 0.00005, "epochs": 10},  # v3
        "I": {"alpha": 0.00625, "min_alpha": 0.000025}, "J": {"alpha": 0.0125, "min_alpha": 0.00005},
        "K": {"alpha": 0.1, "min_alpha": 0.0004}, "A1": {"seed": 1}, "L": {"min_alpha": 0.025},
        "M": {"alpha": 0.0125, "min_alpha": 0.00005, "epochs": 20}, "N": {"alpha": 0.05, "min_alpha": 0.0002, "epochs": 20},  # v4
        "R": {"alpha": 0.035, "min_alpha": 0.00014}, "S": {"alpha": 0.07, "min_alpha": 0.00028}}  # v6
SLOPE, SHIFT = 0.996, 0.030  # Gensim's sigmoid-table read-out (Appendix A)


def main() -> None:
    raise SystemExit("closed-form optimum below assumes degree-proportional starts; use the solved optimum "
                     "(analysis/walk_starts_uniform_spec.md, Part 2) before rerunning")
    from gensim.models import Word2Vec

    run = sys.argv[1]
    cfg = BASE | RUNS[run]
    seed = cfg.pop("seed", SEED)
    walks = cfg.pop("walks")
    k = np.asarray(blog.graph().sum(1)).ravel()
    n = len(k)
    pi = k / k.sum()
    keys = np.array([str(i) for i in range(n)], dtype=object)

    def corpus(rng: np.random.Generator) -> list[list[str]]:
        w = rng.choice(n, size=(walks * n, L), p=pi)
        w[:, 0] = np.repeat(np.arange(n), walks)  # uniform starts (walk_starts_uniform_spec.md)
        return keys[w].tolist()

    class Fresh:
        def __init__(self):
            self.epoch = 0

        def __iter__(self):
            rng = np.random.default_rng([seed, 1000 + self.epoch])
            self.epoch += 1
            yield from corpus(rng)

    m = Word2Vec(sg=1, hs=0, workers=1, seed=seed, **{x: v for x, v in cfg.items() if x != "epochs"})
    m.build_vocab(corpus(np.random.default_rng([12345])))
    t0 = time.perf_counter()
    m.train(Fresh(), total_examples=walks * n, epochs=cfg["epochs"])
    t = time.perf_counter() - t0

    kept = [str(i) for i in range(n) if str(i) in m.wv.key_to_index]
    idx = np.array([m.wv.key_to_index[s] for s in kept])
    U, V = m.wv.vectors[idx].astype(float), m.syn1neg[idx].astype(float)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{run}_vectors.npz", U=U, V=V, ids=np.array([int(x) for x in kept]))  # kept if scoring fails
    trained = blog.balanced(U, V)  # balanced norms

    cum = m.cum_table.astype(np.int64)
    slots = np.diff(np.concatenate([[-1], cum[:-1], [cum[-1] - 1]]))
    q = slots[idx] / cum[-1]
    kappa = np.minimum([(int(m.wv.get_vecattr(s, "sample_int")) + 1) / 2**32 for s in kept], 1.0)
    p = pi[[int(s) for s in kept]] * kappa
    p /= p.sum()
    a = (np.log(p / (cfg["negative"] * q * (1 - p))) + SHIFT) / SLOPE
    optimal = (np.sum(a**2) / len(a)) ** 0.25

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{run}.npz", degree=k[[int(s) for s in kept]], trained=trained, optimal=optimal,
             score_range=np.array([a.min(), a.max()]), train_s=t, settings=json.dumps(cfg | {"walks": walks}))
    print(f"[{run}] {t:.0f}s  nodes {len(kept)}/{n}  optimal norm {optimal:.4f}  "
          f"median trained/optimal {np.median(trained) / optimal:.3f}", flush=True)


if __name__ == "__main__":
    main()
