"""Figure for O1-O3: exact optimal lengths (balanced split) on the factorial graph F and control C.

(a) F, every node: optimal length vs degree, coloured by cell (community size x degree class)
(b) F and C, every node: optimal length vs specificity KL_q
(c) F: centred score norm (gauge-free) vs specificity, coloured by cell - where the balanced result does not carry over
Inputs: results/sampled_target/factorial/{F,C}/defaults/{opt_s0.npz,spec.npz,setup.npz}, F/nodes.npz
Output: results/sampled_target/factorial/objective.png
Run: .venv/bin/python -I scripts/factorial/objective_figure.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_objective import CELLS, lengths  # noqa: E402

R = Path(__file__).resolve().parents[2] / "results/sampled_target/factorial"
nodes = np.load(R / "F/nodes.npz")
cell = {c: (nodes["small"] == c.startswith("small")) & (nodes["high"] == c.endswith("high")) for c in CELLS}
col = {"small_low": "C3", "large_low": "C1", "small_high": "C0", "large_high": "C2"}
lab = {"small_low": "small community, low degree", "large_low": "large community, low degree",
       "small_high": "small community, high degree", "large_high": "large community, high degree"}
balF, devF = lengths(R / "F/defaults/opt_s0.npz")
balC, _ = lengths(R / "C/defaults/opt_s0.npz")
dF, kF = np.load(R / "F/defaults/setup.npz")["degree"], np.load(R / "F/defaults/spec.npz")["kl_q"]
dC, kC = np.load(R / "C/defaults/setup.npz")["degree"], np.load(R / "C/defaults/spec.npz")["kl_q"]
rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 3, figsize=(18, 5.3))
for c in CELLS:
    m = cell[c]
    ax[0].scatter(dF[m] * np.exp(rng.uniform(-0.1, 0.1, m.sum())), balF[m], s=3, alpha=0.5, color=col[c], label=lab[c])
    ax[2].scatter(kF[m], devF[m], s=3, alpha=0.5, color=col[c])
ax[1].scatter(kC, balC, s=3, alpha=0.4, color="0.6", label="control C (no communities)")
for c in CELLS:
    ax[1].scatter(kF[cell[c]], balF[cell[c]], s=3, alpha=0.5, color=col[c])
ax[0].set(xscale="log", xlabel="degree", ylabel="optimal length (balanced split)",
          title="(a) Factorial graph: at the same degree, nodes in small\ncommunities get longer optimal vectors")
ax[1].set(xlabel="specificity KL (nats)", ylabel="optimal length (balanced split)",
          title="(b) Factorial graph (colours) and control (grey):\nlength follows specificity (rank corr. 0.96-0.97)")
ax[2].set(xlabel="specificity KL (nats)", ylabel="centred score norm |X_i - mean| (gauge-free)",
          title="(c) The gauge-free score norm does not separate the\ncommunity sizes: O1 holds only in the balanced split")
ax[0].legend(fontsize=8, markerscale=4), ax[1].legend(fontsize=8, markerscale=4)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(R / "objective.png", dpi=125)
