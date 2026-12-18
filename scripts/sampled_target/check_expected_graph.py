"""Checks for the expected-graph counts with uniform walk starts (analysis/walk_starts_uniform_spec.md, Part 2).

Expected graph of a BA graph's degrees (networkx BA(n, 5, seed 0)): A_ij = k_i k_j / 2E, so each step lands on j
with probability pi_j = k_j / 2E from any node. Walks: 10 from every node (uniform starts), 80 tokens.

C1 (algebra): target.expected_counts_rank1 equals target.expected_counts on the dense A (n = 500), for uniform and
   degree-proportional starts, at the stage0 and defaults settings. Pass: max |J1 - J| / max J <= 1e-10, same for N.
C2 (old law): with starts proportional to degree, J / sum J equals kept kept^T (kept = pi kappa / sum pi kappa),
   the closed form of scripts/step0/optimum_ba.py. Pass: max relative error <= 1e-10.
C3 (Monte Carlo pair counts, as optimum_ba.py's mc_check): n = 40, pi Pareto(1.5) + 1, kappa = min(1, 0.5 / (n pi)),
   window 5 shrinking, uniform starts, 50 walks per node. Pass: rms z of the counts against expected_counts_rank1
   <= 1.5, and rms z against the degree-start prediction >= 2 x that (the test sees the start law).
C4 (Gensim's loss counter, as check_loss_formula.py, same pass rule): n = 500, defaults (shrinking window 5,
   ns_exponent 0.75, sample 1e-3, min_count 5), k = 5, d = 20, frozen vectors 'random' and 'svd', 200 fresh corpora.
   Pass: |formula - mean| <= 3 s.e. and <= 0.1% of the mean, both sets.
Rules written 2026-12-10 before running.
Output: results/sampled_target/expected_graph_check.json
Run: .venv/bin/python -I scripts/sampled_target/check_expected_graph.py

Result, 2026-12-10: C1, C2, C4 passed; C3 failed its power condition (rms z 1.11 vs uniform, 1.13 vs degree
starts). At 50 walks per node the start law changes the counts by at most 3.8%, below their Poisson noise.
C3b (owner, 2026-12-10; written after C3 failed, before C3b ran): C3 unchanged except 8,000 walks per node
(160x). Sizing: C3's z^2 gap between the two predictions was 0.044 at 50 walks per node and grows in proportion
to the walks, so the expected gap is ~7 and the expected rms z against degree starts ~2.9 against the threshold
2 x 1.1 = 2.2. Pass: same two conditions as C3. Run: CHECK=c3b .venv/bin/python -I scripts/sampled_target/check_expected_graph.py
-> results/sampled_target/expected_graph_check_c3b.json (C3's failed result is kept as it is).
"""

import json
import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
from gensim.models import Word2Vec
from gensim.models.word2vec_inner import train_batch_sg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_loss_formula import gensim_loss_terms  # noqa: E402
from target import SETTINGS, expected_counts, expected_counts_rank1, gensim_tables  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sampled_target/expected_graph_check.json"
N, M_BA, R, L, WIN, NEG, D, N_CORPORA, BATCH = 500, 5, 10, 80, 5, 5, 20, 200, 25


def corpus(pi: np.ndarray, walks_per_node: int, rng: np.random.Generator) -> np.ndarray:
    n = len(pi)
    w = rng.choice(n, size=(walks_per_node * n, L), p=pi)
    w[:, 0] = np.repeat(np.arange(n), walks_per_node)
    return w


def c1_c2(pi: np.ndarray, keys: np.ndarray, rng: np.random.Generator) -> dict:
    deg = pi * 2
    A = sp.csr_array(np.outer(deg, deg))
    out = {}
    for setting in ("stage0", "defaults"):
        cfg = SETTINGS[setting]
        model = Word2Vec(vector_size=D, window=WIN, sg=1, hs=0, negative=NEG, workers=1, seed=0, **cfg)
        model.build_vocab(keys[corpus(pi, R, rng)].tolist())
        q, kappa = gensim_tables(model, N)
        for start, s0 in (("uniform", None), ("degree", pi)):
            J, Nn = expected_counts(A, q, kappa, R, L, WIN, NEG, cfg["shrink_windows"], s0=s0)
            J1, N1 = expected_counts_rank1(pi, q, kappa, R, L, WIN, NEG, cfg["shrink_windows"], s0=s0)
            r = dict(J=float(np.abs(J1 - J).max() / J.max()), N=float(np.abs(N1 - Nn).max() / Nn.max()))
            r["pass"] = r["J"] <= 1e-10 and r["N"] <= 1e-10
            if start == "degree":
                kept = pi * kappa / (pi * kappa).sum()
                rel = np.abs(J1 / J1.sum() - np.outer(kept, kept)) / np.outer(kept, kept)
                r["C2_closed_form_rel"] = float(rel[np.outer(kappa, kappa) > 0].max())
                r["C2_pass"] = r["C2_closed_form_rel"] <= 1e-10
            out[f"{setting}_{start}"] = r
    return out


def c3(rng: np.random.Generator, n: int = 40, walks_per_node: int = 50) -> dict:
    pi = rng.pareto(1.5, n) + 1
    pi /= pi.sum()
    kappa = np.minimum(1, 0.5 / (n * pi))
    tok = corpus(pi, walks_per_node, rng)
    keep = rng.random(tok.shape) < kappa[tok]
    J = np.zeros((n, n))
    for s in (t[k] for t, k in zip(tok, keep)):
        b = rng.integers(0, WIN, len(s))
        for r in range(1, WIN + 1):
            use = np.flatnonzero(WIN - b[: len(s) - r] >= r)
            np.add.at(J, (s[use], s[use + r]), 1)
            use = np.flatnonzero(WIN - b[r:] >= r) + r
            np.add.at(J, (s[use], s[use - r]), 1)
    return c3_score(J, pi, kappa, walks_per_node)


def c3b(rng: np.random.Generator, n: int = 40, walks_per_node: int = 8000, chunk: int = 50) -> dict:
    """C3 at 8,000 walks per node, vectorized and drawn in chunks of `chunk` walks per node (same corpus law)."""
    pi = rng.pareto(1.5, n) + 1
    pi /= pi.sum()
    kappa = np.minimum(1, 0.5 / (n * pi))
    J = np.zeros((n, n))
    for _ in range(walks_per_node // chunk):
        tok = corpus(pi, chunk, rng)
        keep = rng.random(tok.shape) < kappa[tok]
        sent = np.broadcast_to(np.arange(len(tok))[:, None], tok.shape)[keep]
        s = tok[keep]  # kept tokens in walk order; sent = walk id of each
        b = rng.integers(0, WIN, len(s))
        for r in range(1, WIN + 1):
            same = sent[r:] == sent[:-r]
            fwd = np.flatnonzero(same & (WIN - b[:-r] >= r))  # center t, context t + r
            np.add.at(J, (s[fwd], s[fwd + r]), 1)
            bwd = np.flatnonzero(same & (WIN - b[r:] >= r)) + r  # center t, context t - r
            np.add.at(J, (s[bwd], s[bwd - r]), 1)
    return c3_score(J, pi, kappa, walks_per_node)


def c3_score(J: np.ndarray, pi: np.ndarray, kappa: np.ndarray, walks_per_node: int) -> dict:
    n = len(pi)
    J = (J + J.T) / 2  # the formula's J is symmetric; compare the symmetrized counts
    q = np.full(n, 1 / n)
    z = {}
    for start, s0 in (("uniform", None), ("degree", pi)):
        pred, _ = expected_counts_rank1(pi, q, kappa, walks_per_node, L, WIN, NEG, True, s0=s0)
        z[start] = float(np.sqrt((((J - pred) / np.sqrt(pred)) ** 2).mean()))
    return dict(rms_z_uniform=z["uniform"], rms_z_degree=z["degree"],
                passed=z["uniform"] <= 1.5 and z["degree"] >= 2 * z["uniform"])


def c4(pi: np.ndarray, keys: np.ndarray, rng: np.random.Generator) -> dict:
    cfg = SETTINGS["defaults"]
    model = Word2Vec(vector_size=D, window=WIN, sg=1, hs=0, negative=NEG, workers=1, seed=0, compute_loss=True, **cfg)
    model.build_vocab(keys[corpus(pi, R, rng)].tolist())
    order = np.array([int(k) for k in model.wv.index_to_key])
    q, kappa = gensim_tables(model, N)
    J, Nn = expected_counts_rank1(pi, q, kappa, R, L, WIN, NEG, cfg["shrink_windows"])
    X = np.log(J) - np.log(Nn)
    u, sv, vt = np.linalg.svd(np.where(np.isfinite(X), X, -20))
    sets = {"random": (rng.normal(0, D**-0.25, (N, D)), rng.normal(0, D**-0.25, (N, D))),
            "svd": (u[:, :D] * np.sqrt(sv[:D]), vt[:D].T * np.sqrt(sv[:D]))}
    work = np.zeros(D, dtype=np.float32)
    seeds = rng.integers(0, 2**32, N_CORPORA)
    out = {}
    for name, (Uin, Vout) in sets.items():
        x = Uin.astype(np.float32) @ Vout.astype(np.float32).T
        formula = float((J * gensim_loss_terms(x) + Nn * gensim_loss_terms(-x)).sum())
        model.wv.vectors[:] = Uin[order].astype(np.float32)
        model.syn1neg[:] = Vout[order].astype(np.float32)
        losses = []
        for cs in seeds:
            sent = keys[corpus(pi, R, np.random.default_rng(cs))]
            total = 0.0
            for b in range(0, len(sent), BATCH):
                model.running_training_loss = 0.0
                train_batch_sg(model, sent[b:b + BATCH].tolist(), 0.0, work, True)
                total += model.running_training_loss
            losses.append(total)
        losses = np.array(losses)
        mean, se = float(losses.mean()), float(losses.std(ddof=1) / np.sqrt(len(losses)))
        diff = formula - mean
        out[name] = dict(formula=formula, gensim_mean=mean, gensim_se=se, diff=diff, z=diff / se, rel=diff / mean,
                         passed=abs(diff) <= 3 * se and abs(diff) <= 1e-3 * mean)
        print(name, out[name], flush=True)
    return out


def main() -> None:
    if os.environ.get("CHECK") == "c3b":  # env, not argv: check_loss_formula reads sys.argv[1] on import
        res = c3b(np.random.default_rng(0))
        (OUT.parent / "expected_graph_check_c3b.json").write_text(json.dumps(res, indent=1))
        print("C3b", res)
        return
    deg = np.array([d for _, d in sorted(nx.barabasi_albert_graph(N, M_BA, seed=0).degree())], dtype=float)
    pi = deg / deg.sum()
    keys = np.array([str(i) for i in range(N)], dtype=object)
    rng = np.random.default_rng(1)
    res = {"C1_C2": c1_c2(pi, keys, rng)}
    print(json.dumps(res["C1_C2"], indent=1), flush=True)
    res["C3"] = c3(np.random.default_rng(0))
    print("C3", res["C3"], flush=True)
    res["C4"] = c4(pi, keys, rng)
    res["all_pass"] = (all(r["pass"] and r.get("C2_pass", True) for r in res["C1_C2"].values())
                       and res["C3"]["passed"] and all(r["passed"] for r in res["C4"].values()))
    OUT.write_text(json.dumps(res, indent=1))
    print("all pass:", res["all_pass"], f"-> {OUT}")


if __name__ == "__main__":
    main()
