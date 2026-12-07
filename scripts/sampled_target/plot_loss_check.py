"""Plot the raw loss check: Gensim's loss on each fresh corpus (dots) vs our formula (line).
Input: results/sampled_target/stage0/loss_check.npz (from check_loss_formula.py)
Output: results/sampled_target/stage0/loss_check.png
Run: .venv/bin/python -I scripts/sampled_target/plot_loss_check.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results/sampled_target/stage0"
raw = np.load(OUT / "loss_check.npz")
titles = {"random": "Random vectors", "svd": "Structured vectors (SVD of the target)"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, name in zip(axes, titles):
    losses, formula = raw[name], float(raw[name + "_formula"])
    ax.plot(np.arange(1, len(losses) + 1), losses, "o", ms=3, color="0.45", label="Gensim, one fresh corpus each")
    ax.axhline(losses.mean(), color="tab:blue", lw=2, label=f"Gensim average: {losses.mean():,.0f}")
    ax.axhline(formula, color="tab:red", lw=2, ls="--", label=f"Our formula: {formula:,.0f}")
    ax.set(title=titles[name], xlabel="Corpus number", ylabel="Total loss on that corpus")
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle("Same frozen vectors: Gensim's own loss on 200 fresh corpora vs our expected-loss formula")
fig.tight_layout()
fig.savefig(OUT / "loss_check.png", dpi=150)
