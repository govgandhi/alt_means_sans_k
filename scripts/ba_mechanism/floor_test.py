"""It. 2b (analysis/ba_turnover_theory.md): is the no-repetition residual corpus noise or an SGD floor?

Trains (if missing) (W, E) = (250, 1), N = 10^4, Gensim defaults A, alpha 0.025, seeds 0-4, on the
nested Fig. 1(d) corpora, then compares median o² per degree bin with It. 2's (50, 1) and (10, 5).
Usage: floor_test.py train SEED  |  floor_test.py eval
Output (eval): results/ba_mechanism/floor_test.{png,json}
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flat_repeat_test import ROOT, components, train  # noqa: E402

CELLS = [(10, 5), (50, 1), (250, 1)]


def evaluate() -> None:
    data = {c: [components(*c, s) for s in range(5)] for c in CELLS}
    d0 = np.concatenate([r[0] for r in data[CELLS[0]]])
    edges = [np.log10(10)]
    for f in np.arange(1.125, np.log10(d0.max()) + 0.125, 0.125):
        if ((np.log10(d0) >= edges[-1]) & (np.log10(d0) < f)).sum() >= 100:
            edges.append(f)
    edges[-1] = np.log10(d0.max()) + 1e-9
    res = {}
    for c in CELLS:
        d, p, o2 = (np.concatenate([r[i] for r in data[c]]) for i in range(3))
        sel = [(np.log10(d) >= a) & (np.log10(d) < b) for a, b in zip(edges[:-1], edges[1:])]
        res[c] = dict(k=np.array([np.exp(np.log(d[s]).mean()) for s in sel]),
                      o2=np.array([np.median(o2[s]) for s in sel]), p=np.array([np.median(p[s]) for s in sel]))
    r = res[(250, 1)]["o2"] / res[(50, 1)]["o2"]
    pchange = np.abs(res[(250, 1)]["p"] / res[(50, 1)]["p"] - 1)
    verdict = ("PASS (corpus noise all the way)" if np.all(r <= 0.35) and np.all(pchange < 0.01)
               else "FLOOR (SGD noise)" if np.all(r >= 0.5) else "INCONCLUSIVE")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for c, col in zip(CELLS, ("tab:red", "tab:purple", "tab:green")):
        ax[0].plot(res[c]["k"], res[c]["o2"], "o-", color=col, label=f"W={c[0]}, E={c[1]}")
    ax[0].set(xscale="log", yscale="log", xlabel="degree", ylabel="median o² (memorized part)",
              title=f"It. 2b: {verdict}")
    ax[1].plot(res[(250, 1)]["k"], r, "o-", color="tab:green")
    ax[1].axhspan(0, 0.35, color="tab:blue", alpha=0.12, label="H: r ≤ 0.35")
    ax[1].axhspan(0.5, max(1.2, r.max() * 1.1), color="tab:orange", alpha=0.12, label="floor: r ≥ 0.5")
    ax[1].axhline(0.2, color="k", ls=":", label="1/5 (count-noise scaling)")
    ax[1].set(xscale="log", xlabel="degree", ylabel="r = o²(250,1) / o²(50,1)", title="per-bin ratio")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results/ba_mechanism/floor_test.png", dpi=130)
    out = {"k": res[CELLS[0]]["k"].tolist(), "ratio": r.tolist(), "parallel_change": pchange.tolist(),
           "o2": {f"W{c[0]}_E{c[1]}": res[c]["o2"].tolist() for c in CELLS}, "verdict": verdict}
    (ROOT / "results/ba_mechanism/floor_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(250, 1, int(sys.argv[2]))
    else:
        evaluate()
