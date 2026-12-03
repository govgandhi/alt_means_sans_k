"""Clock check: does each node's update count alone set how far Gensim gets towards the optimum?

Question: on BlogCatalog, trained norms fall short of the objective part at low degree under Gensim
defaults (analysis/blogcatalog_split_findings.md, finding 2). If the shortfall is undertraining, the
fraction reached should depend only on each node's clock t_i, not on the setting or degree.

Clock: t_i = (updates of node i's center vector per epoch) x epochs x mean step size. Updates are
counted exactly as Gensim's skip-gram does (word2vec_inner.pyx, train_batch_sg): after subsampling
(keep probability kappa), the center at compacted position i draws b_i = W - randint(W) (shrinking
window) and the *input* vector updated is the one at position j, |i - j| <= b_i, j != i. Counts are
averaged over CORPORA fresh corpora (10 walks per node, 80 tokens, uniform starts, as blog.py).
Mean step = (0.025 + 0.0001) / 2, Gensim's linear decay (updates are spread uniformly in time).

Reached fraction: r_i = (mean over 5 fresh-walk seeds of the balanced norm) / (balanced norm of
opt_s0). Fresh runs remove corpus reuse; normal runs are reported alongside, not tested.

Pass rule (written 2026-12-02, before running):
  P1 collapse: pool defaults and sw nodes in log-t bins (4 per decade); in every bin with >= 30 nodes
     of each setting, |median r_defaults - median r_sw| <= 0.05; at least 3 such bins.
  P2 clock beats degree: the same overlap statistic computed in log-degree bins must be larger than
     in log-t bins (largest gap over overlapping bins), otherwise the check cannot tell clock from
     degree.
Inputs:  results/sampled_target/blog/{defaults,sw}/{setup,opt_s*,fresh_s*,normal_s*}.npz, the graph
Outputs: results/sampled_target/blog/clock_check.{json,npz,png}
Run: .venv/bin/python -I scripts/sampled_target/clock_check.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blog import SETTINGS, balanced, graph, out, walks  # noqa: E402

CORPORA, SEED, MEAN_ALPHA = 3, 2026, (0.025 + 0.0001) / 2
OUT = out("defaults").parent


def updates_per_epoch(A, kappa: np.ndarray, window: int, shrink: bool, rng: np.random.Generator) -> np.ndarray:
    n = A.shape[0]
    counts = np.zeros(n)
    for _ in range(CORPORA):
        w = walks(A, rng)
        keep = rng.random(w.shape) < kappa[w]
        order = np.argsort(~keep, axis=1, kind="stable")
        tok = np.where(np.take_along_axis(keep, order, 1), np.take_along_axis(w, order, 1), -1)
        b = window - rng.integers(0, window, tok.shape) if shrink else np.full(tok.shape, window)
        for o in range(1, window + 1):
            centre = (tok[:, :-o] >= 0) & (tok[:, o:] >= 0)
            fwd = centre & (b[:, :-o] >= o)   # centre at i, input at i + o
            bwd = centre & (b[:, o:] >= o)    # centre at i + o, input at i
            counts += np.bincount(tok[:, o:][fwd], minlength=n) + np.bincount(tok[:, :-o][bwd], minlength=n)
    return counts / CORPORA


def norms(setting: str, kind: str, live: np.ndarray) -> np.ndarray:
    files = sorted(out(setting).glob(f"{kind}_s*.npz"))
    return np.array([balanced(*(np.load(f, allow_pickle=True)[k][live] for k in "UV")) for f in files])


def overlap_gap(x: dict, r: dict, min_nodes: int = 30) -> tuple[float, list]:
    lo = min(np.log10(v.min()) for v in x.values())
    edges = 10 ** np.arange(np.floor(lo * 4) / 4, max(np.log10(v.max()) for v in x.values()) + 0.25, 0.25)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = {s: (x[s] >= a) & (x[s] < b) for s in x}
        if all(m.sum() >= min_nodes for m in sel.values()):
            med = {s: float(np.median(r[s][sel[s]])) for s in x}
            rows.append(dict(lo=float(a), hi=float(b), n={s: int(sel[s].sum()) for s in x}, median=med,
                             gap=abs(med["defaults"] - med["sw"])))
    return (max(row["gap"] for row in rows) if rows else np.nan), rows


def main() -> None:
    A = graph()
    rng = np.random.default_rng(SEED)
    res, x_t, x_d, r_f, store = {}, {}, {}, {}, {}
    for s in ("defaults", "sw"):
        cfg, z = SETTINGS[s], np.load(out(s) / "setup.npz")
        live = z["kappa"] > 0
        t = updates_per_epoch(A, z["kappa"], cfg["window"], cfg["shrink_windows"], rng)[live] * cfg["epochs"] * MEAN_ALPHA
        opt = norms(s, "opt", live)
        fresh, normal = norms(s, "fresh", live).mean(0), norms(s, "normal", live).mean(0)
        x_t[s], x_d[s], r_f[s] = t, z["degree"][live], fresh / opt[0]
        store |= {f"{s}_t": t, f"{s}_deg": x_d[s], f"{s}_opt": opt, f"{s}_fresh": fresh, f"{s}_normal": normal}
        res[s] = dict(nodes=int(live.sum()), t_range=[float(t.min()), float(t.max())],
                      opt_start_spread_max=float((opt.max(0) / opt.min(0) - 1).max()),
                      spearman_r_t=float(np.corrcoef(np.argsort(np.argsort(t)), np.argsort(np.argsort(r_f[s])))[0, 1]))
    gap_t, rows_t = overlap_gap(x_t, r_f)
    gap_d, rows_d = overlap_gap(x_d, r_f)
    res["P1"] = dict(max_gap=gap_t, bins=rows_t, passed=bool(len(rows_t) >= 3 and gap_t <= 0.05))
    res["P2"] = dict(max_gap_degree_bins=gap_d, bins=rows_d, passed=bool(gap_d > gap_t))
    np.savez(OUT / "clock_check.npz", **store)
    (OUT / "clock_check.json").write_text(json.dumps(res, indent=1))
    plot(store)
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


def plot(z: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for s, c in (("defaults", "C0"), ("sw", "C3")):
        for k, ls in (("fresh", "-"), ("normal", ":")):
            r = z[f"{s}_{k}"] / z[f"{s}_opt"][0]
            for a, x in zip(ax, (z[f"{s}_t"], z[f"{s}_deg"])):
                e = 10 ** np.arange(np.floor(np.log10(x.min()) * 4) / 4, np.log10(x.max()) + 0.25, 0.25)
                idx = np.digitize(x, e)
                keep = [b for b in np.unique(idx) if (idx == b).sum() >= 30]
                a.plot([np.median(x[idx == b]) for b in keep], [np.median(r[idx == b]) for b in keep], ls,
                       color=c, marker="o", ms=3, label=f"{s} {k}")
    for a, lab in zip(ax, ("clock $t_i$ (updates x mean step)", "degree")):
        a.set_xscale("log"), a.axhline(1, color="k", lw=0.6), a.set_xlabel(lab)
    ax[0].set_ylabel("trained / optimal balanced norm (bin median)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "clock_check.png", dpi=150)


if __name__ == "__main__":
    main()
