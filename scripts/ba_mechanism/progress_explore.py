"""It. 9 step 1, EXPLORATION ONLY (fits allowed; these runs can never serve as tests).

F_i = o_i^2 / S_i against progress x_i = alpha * E * count_i (count_i = node i's tokens per
epoch in the run's corpus), for seed-0 runs with saved vectors: (alpha, W, E) =
(.025, 10, 5), (.0125, 10, 5), (.0125, 10, 10), (.025, 50, 1). S from memorized_noise_S.npz
(W = 10 or 50). Fits on non-hubs (k < 80): saturating exponential, Hill, power law.
Output: results/ba_mechanism/progress_explore.{png,json}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flat_directions import balanced  # noqa: E402
from flat_repeat_test import ROOT, path  # noqa: E402
from train_cell import NestedWalks  # noqa: E402

N = 10_000
RUNS = [(0.025, 10, 5), (0.0125, 10, 5), (0.0125, 10, 10), (0.025, 50, 1)]
FORMS = {
    "sat_exp": (lambda x, A, x0: A * (1 - np.exp(-x / x0)), [1, 10]),
    "hill": (lambda x, A, x0, a: A * (x / x0) ** a / (1 + (x / x0) ** a), [1, 10, 1]),
    "power": (lambda x, c, a: c * x**a, [0.1, 1]),
}


def token_counts(W):
    degree = np.load(ROOT / "data/derived/step0/ba_walks_s0.npz")["strength"]
    walks = NestedWalks(degree, W, 0)
    rng = np.random.default_rng(walks.base)
    t = np.zeros(N)
    for _ in range(W // walks.chunk):
        t += np.bincount(rng.choice(N, size=(walks.chunk * N, 80), p=walks.p).ravel(), minlength=N)
    return t, degree


def main() -> None:
    Sc = np.load(ROOT / "results/ba_mechanism/memorized_noise_S.npz")
    data = []
    for alpha, W, E in RUNS:
        z = np.load(path(W, E, 0, alpha))
        Ub = balanced(z["center"].astype(np.float64), z["context"].astype(np.float64))
        o2 = np.full(N, np.nan)
        o2[z["ids"]] = (Ub[:, 1:] ** 2).sum(1)
        cnt, deg = token_counts(W)
        S = Sc[f"S_W{W}"]
        data.append(dict(run=f"α={alpha} W={W} E={E}", x=alpha * E * cnt, F=o2 / S, k=deg))
    xs = np.concatenate([d["x"][d["k"] < 80] for d in data])
    Fs = np.concatenate([d["F"][d["k"] < 80] for d in data])
    ok = np.isfinite(Fs) & (Fs > 0)
    xs, Fs = xs[ok], Fs[ok]
    fits = {}
    for name, (f, p0) in FORMS.items():
        try:
            p, _ = curve_fit(lambda x, *a: np.log(np.maximum(f(x, *a), 1e-12)), xs, np.log(Fs), p0=p0, maxfev=20000)
            res = np.log(Fs) - np.log(np.maximum(f(xs, *p), 1e-12))
            per_run = {}
            for d in data:
                m = (d["k"] < 80) & np.isfinite(d["F"]) & (d["F"] > 0)
                per_run[d["run"]] = float(np.median(np.log(d["F"][m]) - np.log(np.maximum(f(d["x"][m], *p), 1e-12))))
            fits[name] = {"params": [float(v) for v in p], "rms_log_resid": float(np.sqrt(np.mean(res**2))),
                          "median_log_resid_by_run": per_run,
                          "between_run_spread": float(max(per_run.values()) - min(per_run.values()))}
        except RuntimeError as e:
            fits[name] = {"error": str(e)}
    fig, ax = plt.subplots(figsize=(9, 6))
    cols = ["tab:blue", "tab:red", "tab:green", "tab:purple"]
    for d, c in zip(data, cols):
        nh = d["k"] < 80
        e = np.logspace(np.log10(np.nanmin(d["x"])), np.log10(np.nanmax(d["x"])), 30)
        b = np.digitize(d["x"], e)
        bx = [np.exp(np.log(d["x"][(b == i) & nh]).mean()) for i in np.unique(b[nh]) if ((b == i) & nh).sum() >= 20]
        by = [np.median(d["F"][(b == i) & nh]) for i in np.unique(b[nh]) if ((b == i) & nh).sum() >= 20]
        ax.plot(bx, by, "o-", color=c, ms=3, label=d["run"])
        ax.scatter(d["x"][~nh], d["F"][~nh], marker="x", s=12, color=c, alpha=0.6)
    g = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 200)
    for name, ls in (("sat_exp", "--"), ("hill", "-"), ("power", ":")):
        if "params" in fits[name]:
            ax.plot(g, FORMS[name][0](g, *fits[name]["params"]), "k", ls=ls, lw=1,
                    label=f"{name}: rms {fits[name]['rms_log_resid']:.2f}, run spread {fits[name]['between_run_spread']:.2f}")
    ax.set(xscale="log", yscale="log", xlabel="progress x = α·E·count_i (count per epoch)",
           ylabel="F = o² / S (fraction of noise memorized)", title="It. 9 exploration (seed 0): bin medians (k<80); x = hubs k≥80")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/progress_explore.png", dpi=130)
    (ROOT / "results/ba_mechanism/progress_explore.json").write_text(json.dumps(fits, indent=1))
    print(json.dumps(fits, indent=1))


if __name__ == "__main__":
    main()
