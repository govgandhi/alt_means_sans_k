"""Exponent test figure: optimal norm vs specificity at negative exponent 0.75 (defaults) and 1 (d_exp1).

(a, b) every node: optimal norm against specificity KL_q, coloured by degree, for each exponent
(c) what degree adds once specificity is known: residual after a smooth fit on KL_q, running median by degree
Inputs: results/sampled_target/blog/{defaults,d_exp1}/{spec.npz,opt_s0.npz,spec_check.json}
Output: results/sampled_target/blog/d_exp1/exp_test.png
Run: .venv/bin/python -I scripts/sampled_target/exp_figure.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory import balanced_factors  # noqa: E402

B = Path(__file__).resolve().parents[2] / "results/sampled_target/blog"
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3))
for k, (st, lab, col) in enumerate((("defaults", "exponent 0.75 (Gensim default)", "C1"), ("d_exp1", "exponent 1", "C0"))):
    s = np.load(B / st / "spec.npz")
    o = np.load(B / st / "opt_s0.npz", allow_pickle=True)
    n = np.linalg.norm(balanced_factors(o["U"], o["V"]), axis=1)
    d, kq = s["degree"], s["kl_q"]
    p2 = json.loads((B / st / "spec_check.json").read_text())["P2"]["partial_norm_logdeg_given_klq"]
    sc = ax[k].scatter(kq, n, c=d, s=4, cmap="plasma", norm=LogNorm(), alpha=0.7)
    fig.colorbar(sc, ax=ax[k], label="degree")
    ax[k].set(xlabel="specificity KL (nats)", ylabel="optimal norm",
              title=f"({'ab'[k]}) {lab}: degree's extra effect\nat fixed specificity = {p2:+.2f} (rule: within ±0.2)")
    resid = n - np.polyval(np.polyfit(kq, n, 3), kq)
    e = 10 ** np.linspace(0, np.log10(d.max()), 25)
    mid = [np.median(resid[(d >= a) & (d < b)]) if ((d >= a) & (d < b)).sum() >= 10 else np.nan for a, b in zip(e[:-1], e[1:])]
    ax[2].plot(np.sqrt(e[:-1] * e[1:]), mid, "-o", color=col, ms=3, lw=2, label=lab)
ax[2].axhline(0, color="k", lw=0.7)
ax[2].set(xscale="log", xlabel="degree", ylabel="optimal norm minus what specificity predicts\n(running median)",
          title="(c) Hubs' extra norm at fixed specificity shrinks\n(+0.18 to +0.06); a smaller wiggle remains at exponent 1")
ax[2].legend()
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(B / "d_exp1/exp_test.png", dpi=125)
