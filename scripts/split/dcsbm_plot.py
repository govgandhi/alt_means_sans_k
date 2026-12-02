"""Redraw the DCSBM panel (plotting only; same split and verdicts as dcsbm.py eval).

Top-left: total norm (the norm-degree curve) with s.e. over 5 seeds. Bottom-left: structural part
||p|| vs the exact theory level n_a. Middle: noise part o^2 with s.e. over seeds. Right: theory and
trained (seed 0, as in dcsbm_eval.json) block-cosine matrices on a common 0-1 scale with values.
Run: .venv/bin/python -I scripts/split/dcsbm_plot.py   Output: results/split/dcsbm_eval.png
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcsbm import OUT, K, balanced  # noqa: E402

t = np.load(OUT / "dcsbm_theory.npz")
g, R, q, n_a, cos_th, deg = t["g"], t["R"], t["q"], t["n_a"], t["cos"], t["degree"]
ev = json.load(open(OUT / "dcsbm_eval.json"))
recs = []
for s in range(5):
    z = np.load(OUT / f"dcsbm_vec_s{s}.npz")
    ids = z["ids"]
    Ub, Vb = balanced(z["U"].astype(float), z["V"].astype(float))
    w = np.sqrt(q[ids])[:, None]
    Cfit = np.array([np.linalg.lstsq(Vb * w, R[a, ids] * w[:, 0], rcond=None)[0] for a in range(K)])
    Qs, _ = np.linalg.qr(Cfit.T)
    p = Ub @ Qs
    recs.append(dict(g=g[ids], deg=deg[ids], tot=np.linalg.norm(Ub, axis=1), pn=np.linalg.norm(p, axis=1),
                     o2=(Ub**2).sum(1) - (p**2).sum(1)))
cols = ["tab:blue", "tab:orange", "tab:green"]
fig = plt.figure(figsize=(17, 7))
gs = fig.add_gridspec(2, 4, width_ratios=[1.25, 1.25, 1, 1], hspace=0.35, wspace=0.35)
axT, axS, axN = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
for a in range(K):
    dd_all = np.concatenate([r["deg"][r["g"] == a] for r in recs])
    e = np.logspace(np.log10(dd_all.min()), np.log10(dd_all.max()) + 1e-9, 14)
    rows = []
    for lo, hi in zip(e[:-1], e[1:]):
        per = []
        for r in recs:
            m = (r["g"] == a) & (r["deg"] >= lo) & (r["deg"] < hi)
            if m.sum() >= 4:
                per.append((np.exp(np.log(r["deg"][m]).mean()), np.median(r["tot"][m]), np.median(r["pn"][m]), np.median(r["o2"][m])))
        if len(per) == 5:
            rows.append(np.array(per))
    k = np.array([x[:, 0].mean() for x in rows])
    mean = lambda j: np.array([x[:, j].mean() for x in rows])  # noqa: E731
    se = lambda j: np.array([x[:, j].std(ddof=1) / np.sqrt(5) for x in rows])  # noqa: E731
    axT.errorbar(k, mean(1), se(1), fmt="o-", ms=3, capsize=2, color=cols[a], label=f"block {a}")
    axS.errorbar(k, mean(2), se(2), fmt="o-", ms=3, capsize=2, color=cols[a])
    axS.axhline(n_a[a], color=cols[a], ls="--", lw=1.2)
    axN.errorbar(k, mean(3), se(3), fmt="o-", ms=3, capsize=2, color=cols[a], label=f"block {a}")
axT.set(xscale="log", ylabel="total norm", title="Norm–degree curve (total)")
axT.legend(fontsize=8)
axS.set(xscale="log", xlabel="expected degree", ylabel="structural ‖p‖",
        title=f"Structural part vs theory — P1 {'PASS' if ev['P1'] else 'FAIL'}")
axS.plot([], [], "ko-", ms=3, label="trained (5-seed mean ± s.e.)")
axS.plot([], [], "k--", label="exact theory n_a")
axS.legend(fontsize=8)
axS.set_ylim(min(n_a) - 0.03, max(n_a) + 0.03)
axN.set(xscale="log", yscale="log", xlabel="expected degree", ylabel="noise part o² = ‖u‖² − ‖p‖²",
        title=f"Noise part — P3 {'PASS' if ev['P3'] else 'FAIL'}")
axN.legend(fontsize=8)
cos_tr = np.array(ev["block_cos_trained_seed0"])
for j, (M, name) in enumerate(((cos_th, "theory"), (cos_tr, "trained"))):
    ax = fig.add_subplot(gs[:, 2 + j])
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    for i in range(K):
        for jj in range(K):
            ax.text(jj, i, f"{M[i, jj]:.3f}", ha="center", va="center", color="w" if M[i, jj] < 0.7 else "k", fontsize=10)
    ax.set(xticks=range(K), yticks=range(K), xlabel="block" + (" (seed 0)" if name == "trained" else ""), ylabel="block", title=f"Block cosines: {name}")
fig.colorbar(im, ax=fig.axes[-2:], fraction=0.03, pad=0.02)
fig.suptitle(f"Expected DCSBM (N = 10⁴, K = 3, μ = 0.2), Gensim defaults with sample = 0, 5 seeds — "
             f"P2 {'PASS' if ev['P2'] else 'FAIL'}: max |trained − theory| cosine = {np.abs(cos_tr - cos_th).max():.4f}", fontsize=11)
fig.savefig(OUT / "dcsbm_eval.png", dpi=125, bbox_inches="tight")
print("saved", OUT / "dcsbm_eval.png")
