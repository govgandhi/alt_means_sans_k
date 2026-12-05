"""Link-prediction results (linkpred.py score, 3 splits): optimum vs Gensim, every run as a dot.

Rows: uniform / degree-matched non-edges. Columns: AUC and average precision. Within a panel, one
group per setting x score; black = optimum starts, red = Gensim seeds, x offset by split.
Dashed lines: common neighbours (grey) and preferential attachment (blue), split 0.
Run: python scripts/sampled_target/figure_linkpred.py -> results/sampled_target/linkpred/linkpred.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parents[2] / "results/sampled_target/linkpred"
R = [json.loads((D / f"split{k}/scores.json").read_text()) for k in range(3)]
SET = {"defaults": "defaults", "sw": "S&W", "murray": "PNAS*"}
SCORE = {"dot_uv": "u·v", "cos_center": "cos(center)", "cos_balanced": "cos(balanced)"}
fig, ax = plt.subplots(2, 2, figsize=(15, 9))
for i, neg in enumerate(["uniform", "matched"]):
    for j, met in enumerate(["auc", "ap"]):
        a, ticks = ax[i, j], []
        x = 0
        for s in SET:
            for m in SCORE:
                for k, r in enumerate(R):
                    runs = r[neg][s]["runs"]
                    for kind, col, dx in (("opt", "black", -0.12), ("normal", "tab:red", 0.12)):
                        y = [v[m][met] for n, v in runs.items() if n.startswith(kind)]
                        a.scatter(np.full(len(y), x + dx + (k - 1) * 0.05), y, s=10, color=col, zorder=3)
                ticks.append((x, f"{SET[s]}\n{SCORE[m]}"))
                x += 1
            x += 0.5
        for b, col in (("common_neighbours", "grey"), ("pref_attachment", "tab:blue")):
            a.axhline(R[0][neg]["baselines"][b][met], color=col, ls="--", lw=1, label=b.replace("_", " "))
        if met == "auc":
            a.axhline(0.5, color="black", lw=0.5, ls=":")
        a.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=7)
        a.set(ylabel=met.upper(), title=f"{neg} non-edges, {met.upper()}")
        a.scatter([], [], color="black", s=10, label="optimum (3 starts × 3 splits)")
        a.scatter([], [], color="tab:red", s=10, label="Gensim (5 seeds × 3 splits)")
        a.legend(fontsize=7, loc="lower left")
fig.suptitle("BlogCatalog link prediction, 10% edges held out. *PNAS (window 1) declared uninterpretable before running")
fig.tight_layout()
fig.savefig(D / "linkpred.png", dpi=130)
