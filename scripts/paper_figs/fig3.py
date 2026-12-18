"""Fig. 3 (one column): link prediction with trained vectors and with the exact optimum.

AUC-ROC on held-out edges against degree-corrected non-edges (Aiyappa et al.), per graph: preferential attachment
(PA), common neighbours (CN), Gensim defaults (mean over 5 seeds) and the optimum (start 0); solid = model score
(u_i.v_j + u_j.v_i)/2, hatched = cosine of balanced centre vectors; means over 3 splits. Bars start at AUC 0.5.
Graphs without auc.json are marked "pending". Cora: start gaps 0.43%, 1.96%, 1.29% on splits 0-2 (auc.json); start 1 of split 2 stopped at the round limit unconverged. BlogCatalog: the 12-02 splits (10% held out); others 25%.
Same numbers as scripts/linkpred_pilot/fig_linkpred.py panel (b), restyled to the shared figure style.
Input: results/linkpred_pilot/NAME/auc.json. Output: paper/current/figures/fig3_linkpred.{pdf,png}
Run: .venv/bin/python scripts/paper_figs/fig3.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper_figs"))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from style import COLUMN, MUTED, OPTIMUM, SETTINGS, panel, setup  # noqa: E402

R = ROOT / "results/linkpred_pilot"
OUT = ROOT / "paper/current/figures/fig3_linkpred.pdf"
SEEDS = range(5)
GRAPHS = {"wiki-Vote": "wiki-Vote", "ca-AstroPh": "ca-AstroPh", "BlogCatalog-1202": "BlogCatalog$^\\dagger$",
          "subelj-cora-cora": "Cora"}
PA, CN, TRAINED = "#d9d9d9", "#8c8c8c", "#0072B2"  # settings are greys since #52; trained bars keep the blue
BARS = [("PA", PA, ""), ("CN", CN, ""), ("trained_s", TRAINED, ""), ("optimum_s0", OPTIMUM, ""),
        ("trained_cos_s", TRAINED, "////"), ("optimum_cos_s0", OPTIMUM, "////")]


def main() -> None:
    setup()
    fig, ax = plt.subplots(figsize=(COLUMN, 2.3), constrained_layout=True)
    w = 0.13
    for g, name in enumerate(GRAPHS):
        f = R / name / "auc.json"
        if not f.exists():
            ax.text(g, 0.75, "pending", ha="center", va="center", fontsize=6.5, color=MUTED, rotation=90)
            continue
        res = list(json.loads(f.read_text()).values())
        for i, (key, col, hatch) in enumerate(BARS):
            v = np.mean([np.mean([s["auc"][f"{key}{sd}"] for sd in SEEDS]) if key.endswith("_s") else s["auc"][key]
                         for s in res])
            ax.bar(g + (i - 2.5) * w, v - 0.5, w * 0.9, bottom=0.5, color="white" if hatch else col,
                   edgecolor=MUTED if col == PA else col, hatch=hatch, lw=0.6)
    ax.set_xticks(range(len(GRAPHS)), list(GRAPHS.values()))
    ax.set_xlim(-0.5, len(GRAPHS) - 0.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUC-ROC")
    keys = [Patch(facecolor=PA, edgecolor=MUTED, lw=0.6), Patch(color=CN), Patch(color=TRAINED), Patch(color=OPTIMUM)]
    keys += [tuple(Patch(facecolor="white" if h else c, edgecolor=c, hatch=h, lw=0.6) for c in (TRAINED, OPTIMUM))
             for h in ("", "////")]
    fig.legend(keys, ["PA", "CN", "Gensim", "optimum", "model score", "cosine"],
               handler_map={tuple: HandlerTuple(ndivide=None)}, loc="outside upper center", ncol=3,
               handlelength=1.4, columnspacing=1.0, handletextpad=0.4)
    panel(ax, "")
    ax.texts[-1].remove()  # one-panel figure: no panel letter
    ax.grid(False, axis="x")
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    print("saved", OUT)


if __name__ == "__main__":
    main()
