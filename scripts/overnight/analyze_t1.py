"""Deviation from the frozen spec, requested by the owner after the results were read (2026-12-04): the clock
counted from epoch 1 instead of 0.5 (first epoch excluded as initial randomness). Same rules, same data
(results/overnight/*/reduced.npz); c_i(t) = clock(t) - clock(epoch 1), points with t <= 1 dropped.
Output: results/overnight/t1/ (rules.json, fig_B_clock.png, fig_C_prediction.png).
Run: python -I scripts/overnight/analyze_t1.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402

load0 = A.load


def load1(graph: str, setting: str) -> dict:
    z = load0(graph, setting)
    for E in A.EPOCHS:
        t, c = z[f"E{E}_t"], z[f"E{E}_clock"].astype(np.float64)
        k = int(np.argmin(np.abs(t - 1.0)))
        z[f"E{E}_clock"] = np.where(np.arange(len(t))[:, None] > k, c - c[k], 0.0)
    return z


A.load = load1
A.CLOCK_NOTE = "clock restarted at epoch 1"
A.IN_OUT = A.IN / "t1"
A.IN_OUT.mkdir(exist_ok=True)
orig_savefig = A.plt.Figure.savefig
A.plt.Figure.savefig = lambda self, p, **kw: orig_savefig(self, A.IN_OUT / Path(p).name, **kw)
orig_write = Path.write_text
Path.write_text = lambda self, s, *a, **k: orig_write(A.IN_OUT / self.name if self.name == "rules.json" else self, s, *a, **k)
A.main()
