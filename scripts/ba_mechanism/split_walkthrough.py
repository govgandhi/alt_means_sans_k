"""Walkthrough figure of the structure + memorized-noise split on the Fig. 1(d) expected BA graph.

For each run (W walks per node, E passes; N = 10^4, Gensim defaults A, alpha 0.025, seeds 0-4) the
balanced center vector u_i is split into its component along the exact optimum's single direction
(structural part p_i) and the rest (memorized part, o_i^2 = |u_i|^2 - p_i^2).
Panels: (a) norm-degree curve |u_i| with the exact optimum n0; (b) the split |u|^2 = p^2 + o^2
for the replayed run; (c) structural part p for every run; (d) memorized part o^2 for every run.
Runs missing on disk are skipped (e.g. (250, 1) from floor_test.py before it finishes).
Output: results/ba_mechanism/split_walkthrough.png
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flat_repeat_test import ROOT, components, path  # noqa: E402

N0 = 1.313
RUNS = {(10, 5): ("tab:red", "replayed: 10 walks × 5 passes"),
        (50, 1): ("tab:purple", "fresh: 50 walks × 1 pass"),
        (250, 1): ("tab:green", "fresh: 250 walks × 1 pass")}
EDGES = 10 ** np.arange(np.log10(5), 3.01, 0.125)


def binned(d, y):
    out = [(np.exp(np.log(d[s]).mean()), np.median(y[s])) for a, b in zip(EDGES[:-1], EDGES[1:])
           if (s := (d >= a) & (d < b)).sum() >= 50]
    return np.array(out).T


def main() -> None:
    runs = {c: [np.concatenate(x) for x in zip(*[components(*c, s) for s in range(5)])]
            for c in RUNS if all(path(*c, s).exists() for s in range(5))}
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
    for c, (d, p, o2) in runs.items():
        col, lab = RUNS[c]
        ax[0].plot(*binned(d, np.sqrt(p**2 + o2)), "o-", color=col, label=lab)
        ax[2].plot(*binned(d, p), "o-", color=col, label=lab)
        ax[3].plot(*binned(d, o2), "o-", color=col, label=lab)
    d, p, o2 = runs[(10, 5)]
    k, tot = binned(d, p**2 + o2)
    ax[1].fill_between(k, 0, binned(d, p**2)[1], color="0.75", label="structural² p² (≈ n0² = 1.72)")
    ax[1].fill_between(k, binned(d, p**2)[1], tot, color="tab:red", alpha=0.5, label="memorized o²")
    ax[1].plot(k, tot, "k-", lw=1, label="total |u|²")
    for a in (ax[0], ax[2]):
        a.axhline(N0, color="k", ls=":", label="exact optimum n0 = 1.313")
    ax[0].set(title="(a) norm–degree curve vs the exact optimum", ylabel="balanced norm |u| (bin median)")
    ax[1].set(title="(b) split of the replayed run: |u|² = p² + o²", ylabel="squared norm")
    ax[2].set(title="(c) structural part: along the optimum's direction", ylabel="p (bin median)", ylim=(1.2, 1.45))
    ax[3].set(title="(d) memorized part: everything orthogonal to it", ylabel="o² (bin median)", yscale="log")
    for a in ax:
        a.set(xscale="log", xlabel="degree")
        a.legend(fontsize=8)
    fig.suptitle("Expected BA graph, N = 10⁴, Gensim defaults, 5 seeds pooled; the objective's optimum gives every node the same vector")
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/split_walkthrough.png", dpi=130)


if __name__ == "__main__":
    main()
