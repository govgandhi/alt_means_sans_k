"""Test the peak law k_peak ∝ 1/t (analysis/ba_turnover_theory.md, 'Peak theory').

Plain full-batch GD toy (expected Chung-Lu graph, window 1, k = 5, noise pi), n = 600,
d = 16, corpus N and 4N pairs, seeds 0-2, snapshots t = 500 * 2^j up to 32,000, lr 0.02, degree weights capped at 60.
Outputs: results/ba_mechanism/toy_peak_check.{json,png}. Run: python3 scripts/ba_mechanism/toy_peak_check.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

n, d, k, lr, N0, W_CAP = 600, 16, 5, 0.02, 300_000, 60.0
SNAPS = [500 * 2**j for j in range(7)]
JOBS = [(s, z) for s in (0, 1, 2) for z in (N0, 4 * N0)]
OUT = Path(__file__).resolve().parents[2] / "results/ba_mechanism/toy_peak_check"


def run(job):
    seed, size = job
    w = np.minimum(2 * (1 - np.random.default_rng(seed).random(n)) ** (-1 / 1.5), W_CAP)
    pi = w / w.sum()
    pairs = np.random.default_rng(1000 + seed).choice(n * n, size=size, p=np.outer(pi, pi).ravel())
    C = np.bincount(pairs, minlength=n * n).reshape(n, n)
    Wp, Wm = n * C / size, k * n * np.outer(C.sum(1) / size, pi)
    r = np.random.default_rng(seed + 100)
    U, V = r.normal(0, 0.1, (n, d)), r.normal(0, 0.1, (n, d))
    norms = {}
    for t in range(1, SNAPS[-1] + 1):
        X = U @ V.T
        R = -Wp * expit(-X) + Wm * expit(X)
        U, V = U - lr * R @ V, V - lr * R.T @ U
        if t in SNAPS:
            if not np.isfinite(U).all():
                raise FloatingPointError(f'diverged: seed {seed}, N {size}, t {t}')
            P, S, _ = np.linalg.svd(U @ V.T)
            norms[t] = np.linalg.norm(P[:, :d] * np.sqrt(S[:d]), axis=1).tolist()
    return seed, size, w.tolist(), norms


def curve(w, y):
    lw = np.log(w)
    edges = np.arange(lw.min(), lw.max() + 0.5, np.log(10) / 5)  # 5 bins per decade
    idx = np.digitize(lw, edges)
    keep = [b for b in np.unique(idx) if (idx == b).sum() >= 8]
    x = np.array([lw[idx == b].mean() for b in keep])
    m = np.array([y[idx == b].mean() for b in keep])
    return x, m, np.log(10) / 5


def peak(x, m):
    i = int(np.argmax(m))
    if i == 0 or i == len(m) - 1:
        return None
    a, b, _ = np.polyfit(x[i - 1:i + 2], m[i - 1:i + 2], 2)
    return float(-b / (2 * a))


def main() -> None:
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(run, JOBS))
    rows = []
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for seed, size, w, norms in res:
        w = np.array(w)
        for j, t in enumerate(SNAPS):
            x, m, width = curve(w, np.array(norms[t]))
            rows.append({"seed": seed, "N": size, "t": t, "log_kpeak": peak(x, m / m.mean()), "bin_width": width})
            if seed == 0:
                a = ax[0] if size == N0 else ax[1]
                a.plot(np.exp(x), m / m.mean(), "o-", ms=3, color=plt.cm.viridis(j / 6), label=f"t={t}")
    pk = [r for r in rows if r["log_kpeak"] is not None]
    slope = float(np.polyfit(np.log([r["t"] for r in pk]), [r["log_kpeak"] for r in pk], 1)[0]) if len(pk) > 2 else None
    pairs = []
    for s in (0, 1, 2):
        for t in SNAPS:
            a = [r["log_kpeak"] for r in rows if r["seed"] == s and r["t"] == t]
            if None not in a:
                pairs.append(abs(a[0] - a[1]) <= np.log(10) / 5)
    q1 = slope is not None and -1.25 <= slope <= -0.75
    q2 = bool(pairs) and float(np.mean(pairs)) >= 0.8
    for i, size in enumerate((N0, 4 * N0)):
        ax[i].set(xscale="log", xlabel="expected degree", ylabel="balanced norm / mean",
                  title=f"seed 0, corpus {size // 1000}k pairs")
        ax[i].legend(fontsize=7)
        sel = [r for r in pk if r["N"] == size]
        ax[2].scatter([r["t"] for r in sel], [np.exp(r["log_kpeak"]) for r in sel],
                      marker="o" if i == 0 else "s", label=f"{size // 1000}k pairs")
    if pk:
        tt = np.array(SNAPS, float)
        c = np.exp(np.mean([r["log_kpeak"] + np.log(r["t"]) for r in pk]))
        ax[2].plot(tt, c / tt, "k:", label="theory: k_peak ∝ 1/t")
    ax[2].set(xscale="log", yscale="log", xlabel="training steps t", ylabel="peak degree",
              title=f"fitted slope {slope if slope is None else round(slope, 2)} (theory −1)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=130)
    OUT.with_suffix(".json").write_text(json.dumps({"slope": slope, "Q1_pass": q1,
        "Q2_share": float(np.mean(pairs)) if pairs else None, "Q2_pass": q2, "rows": rows}, indent=1))
    print(f"interior peaks: {len(pk)}/{len(rows)}; slope {slope}; Q1 {q1}; "
          f"Q2 share {np.mean(pairs) if pairs else None} ({len(pairs)} pairs); Q2 {q2}")
    for r in rows:
        print(r["seed"], r["N"], r["t"], None if r["log_kpeak"] is None else round(np.exp(r["log_kpeak"]), 2))


if __name__ == "__main__":
    main()
