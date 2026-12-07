"""How does training read frequency? Shortfall from the optimum against frequency and specificity, per node.

Shortfall of node i in a run: s_i = 1 - (trained balanced norm / optimal balanced norm), defaults setting.
Frequency: degree (also the expected positive pair count, the node's update count per epoch).
Specificity: KL_q from spec_check.py.
Runs used (all already saved; no training): Gensim 5-epoch fresh walks (mean of 5 seeds, clock_check.npz),
smooth walk 5 epochs (report_series.npz, K16000, end), Gensim 30-epoch fresh run at epochs 5 and 10
(trajectory_E30.npz).
Rule (written 2026-12-03, before running), for the Gensim 5-epoch fresh runs:
  F1  at fixed specificity, frequency sets the shortfall: partial Spearman(s, log degree | KL_q) <= -0.5;
  F2  at fixed frequency, specificity does not: |partial Spearman(s, KL_q | log degree)| <= 0.2.
The other runs are reported with the same numbers, not tested.
Output: results/sampled_target/blog/defaults/freq_channel.{json,png}
Run: .venv/bin/python -I scripts/sampled_target/freq_channel.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

BLOG = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
O = BLOG / "defaults"


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def partial(a, b, c):
    ra, rb, rc = rank(a), rank(b), rank(c)
    res = lambda y: y - np.polyval(np.polyfit(rc, y, 1), rc)  # noqa: E731
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


sp = np.load(O / "spec_check.npz")
deg, kq, nstar, pairs = sp["degree"], sp["kl_q"], sp["norm"], sp["pairs"]
cc = np.load(BLOG / "clock_check.npz")
assert np.allclose(cc["defaults_opt"][0], nstar, rtol=1e-6)
rs = np.load(O / "smooth/report_series.npz")
tr = np.load(BLOG / "trajectory_E30.npz")
ep30 = tr["progress"] * 30
runs = {"Gensim, 5 epochs (5 fresh seeds)": cc["defaults_fresh"] / nstar,
        "smooth walk, 5 epochs": rs["K16000_ratio"][-1],
        "Gensim, epoch 5 of 30": tr["norm"][int(np.argmin(abs(ep30 - 5)))] / nstar,
        "Gensim, epoch 10 of 30": tr["norm"][int(np.argmin(abs(ep30 - 10)))] / nstar}
ld = np.log(deg)
res = {}
for name, r in runs.items():
    s = 1 - r
    res[name] = dict(partial_s_logdeg_given_kl=partial(s, ld, kq), partial_s_kl_given_logdeg=partial(s, kq, ld),
                     partial_s_logpairs_given_kl=partial(s, np.log(pairs), kq), median_shortfall_deg1=float(np.median(s[deg == 1])))
g = res["Gensim, 5 epochs (5 fresh seeds)"]
res["F1_passed"] = g["partial_s_logdeg_given_kl"] <= -0.5
res["F2_passed"] = abs(g["partial_s_kl_given_logdeg"]) <= 0.2
(O / "freq_channel.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

s = 1 - runs["Gensim, 5 epochs (5 fresh seeds)"]
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
rng = np.random.default_rng(0)
jit = deg * np.exp(rng.uniform(-0.12, 0.12, len(deg)))
c = ax[0].scatter(jit, s, c=kq, s=4, alpha=0.7)
fig.colorbar(c, ax=ax[0], label="specificity KL (nats)")
ax[0].set(xscale="log", xlabel="degree (each dot one node)", ylabel="shortfall = 1 - trained / optimal norm",
          title="(a) Shortfall falls with degree;\ndoes colour (specificity) sort it at fixed degree?")
c = ax[1].scatter(kq, s, c=deg, s=4, cmap="plasma", norm=LogNorm(), alpha=0.7)
fig.colorbar(c, ax=ax[1], label="degree")
ax[1].set(xlabel="specificity KL (nats)", ylabel="shortfall", title="(b) Shortfall against specificity, coloured by degree")
names = list(runs)
x = np.arange(len(names))
ax[2].bar(x - 0.2, [res[n]["partial_s_logdeg_given_kl"] for n in names], 0.4, label="degree, specificity held fixed")
ax[2].bar(x + 0.2, [res[n]["partial_s_kl_given_logdeg"] for n in names], 0.4, label="specificity, degree held fixed")
ax[2].axhline(0, color="k", lw=0.7)
ax[2].set_xticks(x, [n.replace(", ", ",\n") for n in names], fontsize=8)
ax[2].set(ylabel="partial rank correlation with shortfall", title="(c) What sets the shortfall, run by run")
ax[2].legend(fontsize=8)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(O / "freq_channel.png", dpi=125)
