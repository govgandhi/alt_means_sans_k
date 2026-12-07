"""Deviation from the frozen spec, chosen by the owner after the results were read (2026-12-04): the clock is
counted from epoch 0 (all nudging), and points before epoch 1 are not judged. Same rules, same data.
Epoch-0 nudging before 0.5 is exact from reduced.npz: within epoch 0 a node's pairs are split equally over
chunks, so c[0, 0.5] = c[0.5, 1] x (mean step over [0, 0.5]) / (mean step over [0.5, 1]).
Output: results/overnight/c0/ (rules.json, figures).
Run: python -I scripts/overnight/analyze_c0.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402
from train_run import A0, A1  # noqa: E402

load0 = A.load


def load_c0(graph: str, setting: str) -> dict:
    z = load0(graph, setting)
    for E in A.EPOCHS:
        t, c = z[f"E{E}_t"], z[f"E{E}_clock"].astype(np.float64)
        k1 = int(np.argmin(np.abs(t - 1.0)))
        mean_a = lambda a, b: A0 - (A0 - A1) * (a + b) / 2 / E  # noqa: E731
        first_half = c[k1] * mean_a(0, 0.5) / mean_a(0.5, 1)
        c0 = c + first_half[None, :]
        z[f"E{E}_clock"] = np.where((t >= 1.0)[:, None], c0, 0.0)
    return z


A.load = load_c0
A.CLOCK_NOTE = "clock from epoch 0, judged from epoch 1"
OUT = A.IN / "c0"
OUT.mkdir(exist_ok=True)
sf = A.plt.Figure.savefig
A.plt.Figure.savefig = lambda self, p, **kw: sf(self, OUT / Path(p).name, **kw)
wt = Path.write_text
Path.write_text = lambda self, s, *a, **k: wt(OUT / self.name if self.name == "rules.json" else self, s, *a, **k)
A.main()
