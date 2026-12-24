"""Fig. 1(c) and Fig. 2(a) candidates: an expected degree-corrected block model whose optimum carries no degree
information within a community, against Gensim's trained norms. Fig. 1(c): Gensim defaults, one corpus reused for all
epochs (mode normal). Fig. 2(a): the three settings of blog.py (defaults, murray, sw), a fresh corpus every epoch
(mode fresh: epoch e draws walks with rng [S, e]; epoch 0 is the reused corpus), nothing else changed.

Graph (fixed, seed 0): expected DC-SBM, n = 3000 nodes in K = 3 communities of 1500 / 900 / 600 nodes; block affinities
1 inside, 0.05 between; degree weights theta = 5 (1 - u)^(-2/3) (Pareto tail, degree exponent 2.5). A walk step from
i lands on j with probability proportional to theta_j B[g_i, g_j] (self-steps included, as for the expected BA graph).
Corpus per seed S = 0..4: 10 walks of 80 tokens from every node (uniform starts), rng [S, 0], reused for all epochs, as
in Fig. 1(c). Settings: blog.py SETTINGS. Gensim's tables q, kappa come from seed S's corpus (rng [S, 0]), so each
seed and setting has its own exact target and optimum (blog.py convention); fresh runs share that optimum.
Stages (outputs in results/illustration/sbm/SETTING/seedS/, blog.py's layout; SETTING defaults to defaults):
  setup S [SETTING]          .venv      corpus, Gensim tables, exact J, N (target.expected_counts)
                                        -> setup.npz, target.npy, corpus.npy
  optimum                    .venv-toy  blog.py's solver (float64 stage on CPU with BLOG_F64=1):
              BLOG_OUT=results/illustration/sbm BLOG_SEED=S [BLOG_F64=1] python scripts/sampled_target/blog.py \
              optimum SETTING START    (START = 0, 1)
  train S [SETTING] [MODE] [E]  .venv   Gensim, MODE normal (reused corpus) or fresh; E epochs (default: the setting's)
                                        -> MODE_sS.npz, or MODE_eE_sS.npz when E is given
  summary [SETTING] [MODE] [E]  .venv   per-node degree, community, balanced norms (optimum = start with the lowest
                                        final loss; trained) for every seed -> summary_SETTING_MODE[_eE].npz
  epochcheck                    .venv   the epoch-series rule below, from the defaults summaries -> epoch_rule.json
Epoch series (owner-approved spec, 2026-12-23; rule written before running): Gensim defaults, E = 5, 10, 15, 20, each run
from the initial step size (alpha 0.025 -> 0.0001 over E epochs), reused corpus and fresh walks, seeds 0-4; the optima
are the same 15 accepted ones (E does not enter the expected loss's minimum). Per community, r = mean over its nodes of
trained / optimal balanced norm (per seed). Rule: reused, r(20) - r(5) > 2 s.e. over seeds in every community; fresh,
every degree-bin mean of trained / optimal (Fig. 1 bins, >= 10 nodes) within [0.95, 1.05] at every E. Either part
failing is reported as failed. E = 5 also re-runs the 5-epoch outputs under the new name (determinism check).
Acceptance (paper rule): an optimum is accepted when its 3 solver starts agree in every degree-bin median (log bins,
>= 10 live nodes) within 0.5%; rejected optima are kept and flagged (owner, 2026-12-22), never dropped.
Determinism: graph rng [0, 1]; corpus rng [S, 0] (fresh epochs [S, e]); Gensim seed S with workers = 1 and
PYTHONHASHSEED = 0 (Gensim seeds each vector with Python's hash of the word, randomized per process otherwise);
solver starts seeded 0, 1, 2 (blog.py); Gensim's BLAS checked before every training run (blog.blas_ok).
Provenance: summary writes provenance.json (git commit, sha256 of every script used, package versions, host, env).
Run: scripts/paper_figs/run_sbm_cluster.sh on ash (GPUs 0-3); every stage skips finished outputs
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/sampled_target")]
from blog import SETTINGS  # noqa: E402
BASE = ROOT / "results/illustration/sbm"
SIZES, B_IN, B_OUT, KMIN, TAIL, GRAPH_SEED, SEEDS = (1500, 900, 600), 1.0, 0.05, 5.0, 2.5, 0, range(5)
R, L, NEG = 10, 80, 5


def out(seed: int, setting: str = "defaults") -> Path:
    return BASE / setting / f"seed{seed}"


def model_graph() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([GRAPH_SEED, 1])
    g = np.repeat(np.arange(len(SIZES)), SIZES)
    theta = KMIN * (1 - rng.random(len(g))) ** (-1 / (TAIL - 1))
    B = np.full((len(SIZES),) * 2, B_OUT) + (B_IN - B_OUT) * np.eye(len(SIZES))
    return np.outer(theta, theta) * B[g][:, g], g


def corpus(A: np.ndarray, seed: int | list[int]) -> np.ndarray:
    rng = np.random.default_rng(seed if isinstance(seed, list) else [seed, 0])
    cum = np.cumsum(A / A.sum(1, keepdims=True), axis=1)
    w = np.empty((A.shape[0] * R, L), dtype=np.int64)
    w[:, 0] = np.repeat(np.arange(A.shape[0]), R)
    for t in range(1, L):
        c = cum[w[:, t - 1]]
        w[:, t] = np.minimum((c < rng.random((len(c), 1)) * c[:, -1:]).sum(1), A.shape[0] - 1)
    return w


def keys(n: int) -> np.ndarray:
    return np.array([str(i) for i in range(n)], dtype=object)


def save_graph() -> None:
    A, g = model_graph()
    BASE.mkdir(parents=True, exist_ok=True)
    np.savez(BASE / "graph.npz", theta=np.sqrt(np.diag(A)), community=g, sizes=np.array(SIZES), b_in=B_IN, b_out=B_OUT,
             expected_degree=A.sum(1))


def setup(seed: int, setting: str = "defaults") -> None:
    from gensim.models import Word2Vec

    from expected_graph import tables
    from target import expected_counts

    A, g = model_graph()
    cfg = SETTINGS[setting]
    w = corpus(A, seed)
    m = Word2Vec(sg=1, hs=0, negative=NEG, workers=1, seed=seed, **cfg)
    m.build_vocab(keys(len(g))[w].tolist())
    q, kappa = tables(m, len(g), int)
    J, Nn = expected_counts(sp.csr_array(A), q, kappa, R, L, cfg["window"], NEG, cfg["shrink_windows"])
    o = out(seed, setting)
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / "setup.npz", degree=A.sum(1), q=q, kappa=kappa, community=g)
    np.save(o / "target.npy", np.stack([J, Nn]))
    np.save(o / "corpus.npy", w)
    tok = np.bincount(w.ravel(), minlength=len(g))
    print(f"[setup {setting} s{seed}] {len(g)} nodes, {int((kappa == 0).sum())} dropped, {int((kappa < 1).sum())} subsampled, "
          f"tokens per node {tok.min()}-{tok.max()}", flush=True)


def train(seed: int, setting: str = "defaults", mode: str = "normal", epochs: str | None = None) -> None:
    from gensim.models import Word2Vec

    from blog import blas_ok

    err = blas_ok()

    cfg, n = SETTINGS[setting], sum(SIZES)
    w = np.load(out(seed, setting) / "corpus.npy")
    sents = keys(n)[w].tolist()

    class Fresh:  # epoch e: walks with rng [seed, e]; epoch 0 is the reused corpus
        def __init__(self):
            self.epoch = 0

        def __iter__(self):
            s = sents if self.epoch == 0 else keys(n)[corpus(model_graph()[0], [seed, self.epoch])].tolist()
            self.epoch += 1
            yield from s

    m = Word2Vec(sg=1, hs=0, negative=NEG, workers=1, seed=seed, alpha=0.025, min_alpha=0.0001, **cfg)
    m.build_vocab(sents)
    E = int(epochs) if epochs else cfg["epochs"]
    m.train(Fresh() if mode == "fresh" else sents, total_examples=len(sents), epochs=E)
    U, V = np.zeros((n, cfg["vector_size"])), np.zeros((n, cfg["vector_size"]))
    for key, i in m.wv.key_to_index.items():
        U[int(key)], V[int(key)] = m.wv.vectors[i], m.syn1neg[i]
    np.savez(out(seed, setting) / (f"{mode}_e{E}_s{seed}.npz" if epochs else f"{mode}_s{seed}.npz"), U=U, V=V, blas_err=err)


def balanced(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def accepted(deg: np.ndarray, live: np.ndarray, norms: list[np.ndarray]) -> tuple[bool, float]:
    from blog import log_bins

    idx = np.digitize(deg[live], log_bins(deg[live]))
    groups = [idx == b for b in np.unique(idx) if (idx == b).sum() >= 10]
    med = np.array([[np.median(n[live][k]) for k in groups] for n in norms])
    spread = float((med.max(0) / med.min(0) - 1).max())
    return spread <= 0.005, spread


def provenance() -> None:
    import hashlib
    import json
    import os
    import platform
    import subprocess
    from importlib.metadata import version

    files = ["scripts/paper_figs/fig1c_sbm.py", "scripts/paper_figs/run_sbm_cluster.sh", "scripts/sampled_target/blog.py",
             "scripts/sampled_target/target.py", "scripts/sampled_target/expected_graph.py", "scripts/check_control_gensim.py"]
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = {"git_commit": commit or os.environ.get("SBM_GIT_COMMIT", "unknown"), "host": platform.node(),
           "python": platform.python_version(), "env": {k: os.environ.get(k) for k in ("PYTHONHASHSEED", "OMP_NUM_THREADS")},
           "sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files if (ROOT / p).exists()},
           "packages": {p: version(p) for p in ("numpy", "scipy", "gensim")}}
    (BASE / "provenance.json").write_text(json.dumps(rec, indent=1))


def summary(setting: str = "defaults", mode: str = "normal", epochs: str | None = None) -> None:
    tag = f"{mode}_e{epochs}" if epochs else mode
    provenance()
    res = {}
    for s in SEEDS:
        z = np.load(out(s, setting) / "setup.npz")
        starts = [np.load(f, allow_pickle=True) for f in sorted(out(s, setting).glob("opt_s*.npz"))]
        loss = [float(x["hist"][-1][2]) for x in starts]
        best = starts[int(np.argmin(loss))]
        tr = np.load(out(s, setting) / f"{tag}_s{s}.npz")
        res[f"s{s}_optimum"] = balanced(best["U"], best["V"])
        res[f"s{s}_trained"] = balanced(tr["U"], tr["V"])
        g, live = z["community"], z["kappa"] > 0
        res[f"s{s}_live"] = live
        ok, spread_bins = accepted(z["degree"], live, [balanced(x["U"], x["V"]) for x in starts])
        res[f"s{s}_accepted"], res[f"s{s}_start_bin_spread"], res[f"s{s}_final_losses"] = ok, spread_bins, np.array(loss)
        res[f"s{s}_dropped_by_min_count"] = int((~live).sum())
        spread = [np.ptp(res[f"s{s}_optimum"][live & (g == c)]) / res[f"s{s}_optimum"][live & (g == c)].mean()
                  for c in range(len(SIZES))]
        res[f"s{s}_within_community_spread"] = np.array(spread)
        print(f"{setting} {tag} seed {s}: {len(starts)} starts, accepted {ok} (bin-median spread {spread_bins:.2e}), "
              f"{int((~live).sum())} dropped by min_count, within-community optimum spread {np.round(spread, 4)}")
    np.savez(BASE / f"summary_{setting}_{tag}.npz", degree=z["degree"] * 10 / z["degree"].mean(), community=z["community"],
             sizes=np.array(SIZES), **res)


def epochcheck() -> None:
    import json

    from blog import log_bins

    EP, res = (5, 10, 15, 20), {}
    for mode in ("normal", "fresh"):
        z = {E: np.load(BASE / f"summary_defaults_{mode}_e{E}.npz") for E in EP}
        g, deg = z[5]["community"], z[5]["degree"]
        r = {E: np.array([[np.mean(z[E][f"s{s}_trained"][g == c] / z[E][f"s{s}_optimum"][g == c]) for c in range(len(SIZES))]
                          for s in SEEDS]) for E in EP}  # seeds x communities
        res[mode] = {"r_mean": {E: r[E].mean(0).tolist() for E in EP}, "r_se": {E: (r[E].std(0, ddof=1) / np.sqrt(len(SEEDS))).tolist() for E in EP}}
        if mode == "normal":
            d = r[20] - r[5]
            se = d.std(0, ddof=1) / np.sqrt(len(SEEDS))
            res[mode]["pass"] = bool(np.all(d.mean(0) > 2 * se))
            res[mode]["r20_minus_r5"], res[mode]["se"] = d.mean(0).tolist(), se.tolist()
        else:
            idx = np.digitize(deg, log_bins(deg))
            bins = [b for b in np.unique(idx) if (idx == b).sum() >= 10]
            worst = {E: max(abs(np.mean([np.mean(z[E][f"s{s}_trained"][idx == b] / z[E][f"s{s}_optimum"][idx == b]) for s in SEEDS]) - 1)
                            for b in bins) for E in EP}
            res[mode]["worst_bin_deviation"] = worst
            res[mode]["pass"] = bool(all(w <= 0.05 for w in worst.values()))
        for s in SEEDS:  # determinism: E = 5 under the new name against the original 5-epoch run
            old = np.load(out(s) / f"{mode}_s{s}.npz")["U"]
            res[mode].setdefault("e5_identical_to_original", []).append(bool(np.array_equal(np.load(out(s) / f"{mode}_e5_s{s}.npz")["U"], old)))
    (BASE / "epoch_rule.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1]
    rest = sys.argv[2:]
    if stage == "graph":
        save_graph()
    elif stage == "summary":
        summary(*rest)
    elif stage == "epochcheck":
        epochcheck()
    else:
        {"setup": setup, "train": train}[stage](int(rest[0]), *rest[1:])
