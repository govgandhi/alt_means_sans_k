"""R3 check: apply the pre-written reading of analysis/linkpred_design.md (lines 41-44) to the committed
auc.json files behind Fig. 3: difference d = optimum AUC - mean trained AUC per split; 'resolved' if same sign in
all 3 splits and |d| > 2 x trained seed s.d. in each split; resolved |d| < 0.005 = 'negligible in practice'.
Also reproduces every number in Sec. III D and the Fig. 3 caption.
Run: uv run --no-project --with numpy python -I checks/linkpred_rule.py WT_ROOT"""
import json, sys
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]) / "results/linkpred_pilot"
for g in ["wiki-Vote", "ca-AstroPh", "BlogCatalog-1202", "subelj-cora-cora"]:
    d = json.loads((R / g / "auc.json").read_text())
    for score, tk, ok in (("model", "trained_s", "optimum_s0"), ("cosine", "trained_cos_s", "optimum_cos_s0")):
        ds, sd = [], []
        for s in d.values():
            t = np.array([s["auc"][f"{tk}{i}"] for i in range(5)])
            ds.append(s["auc"][ok] - t.mean()); sd.append(t.std(ddof=1))
        ds, sd = np.array(ds), np.array(sd)
        resolved = bool((np.sign(ds) == np.sign(ds[0])).all() and (np.abs(ds) > 2 * sd).all())
        verdict = ("optimum better" if ds[0] > 0 else "trained better") if resolved else "unresolved"
        if resolved:
            verdict += ", negligible (<0.005)" if np.abs(ds).max() < 0.005 else ", NOT negligible (>=0.005)"
        print(f"{g:18s} {score:6s} d per split {np.round(ds, 4)}  2*sd {np.round(2 * sd, 4)}  -> {verdict}")
