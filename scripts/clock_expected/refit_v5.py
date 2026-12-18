"""Exploratory refit of the v4 noise law with a wider exponent range (analysis/clock_expected_protocol.md, v5).

Same data, measure and score as score_v4.py (fit set J, A, D, M, F, N); only the grid widens: a, b, c, e in [-1, 3],
steps 0.05 (v4 limited c, e to [-1, 1]; e hit its edge). Labelled exploratory: chosen after seeing v4.
Writes the frozen law (exponents, common grid, curve G) used to predict the v5 runs before they are trained.
Output: results/clock_expected/law_v5.json
Run: .venv/bin/python -I scripts/clock_expected/refit_v5.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_v4 as s4  # noqa: E402

s4.GRID = np.round(np.arange(-1, 3.0001, 0.05), 2)
s4.GRIDCE = np.round(np.arange(-1, 3.0001, 0.05), 2)


def main() -> None:
    TA = s4.tables(10)
    curves = {r: s4.binned(*s4.node_curve(r, TA)[1:]) for r in s4.FIT + ["A1"]}
    score, P = s4.fit(curves, s4.FIT)
    out = {k: P[k] for k in "abce"} | {"score": score, "v4_score": 0.030839357890691744,
                                        "grid": P["grid"].tolist(), "G": P["G"].tolist()}
    (s4.IN / "law_v5.json").write_text(json.dumps(out, indent=1))
    print({k: out[k] for k in ("a", "b", "c", "e", "score", "v4_score")})


if __name__ == "__main__":
    main()
