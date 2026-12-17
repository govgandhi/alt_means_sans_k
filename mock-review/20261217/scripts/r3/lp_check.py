"""R3 check: recompute the Sec. III D / Fig. 3 numbers from committed auc.json files."""
import json, sys
from pathlib import Path
import numpy as np
W = Path(sys.argv[1])
R = W / "results/linkpred_pilot"
for g in ["wiki-Vote", "ca-AstroPh", "BlogCatalog-1202", "subelj-cora-cora"]:
    d = json.loads((R / g / "auc.json").read_text())
    print("==", g, "splits:", list(d.keys()))
    s0 = list(d.values())[0]
    print("   keys:", sorted(s0.keys()))
    print("   auc keys:", sorted(s0["auc"].keys()))
    diffs, cdiffs, sds = [], [], []
    for k, s in d.items():
        a = s["auc"]
        tr = np.array([a[f"trained_s{i}"] for i in range(5)])
        tc = np.array([a[f"trained_cos_s{i}"] for i in range(5)])
        sds += [tr.std(ddof=1), tc.std(ddof=1)]
        diffs.append(a["optimum_s0"] - tr.mean()); cdiffs.append(a["optimum_cos_s0"] - tc.mean())
        extra = {kk: vv for kk, vv in s.items() if kk != "auc"}
        print(f"   {k}: PA {a['PA']:.4f} CN {a['CN']:.4f} trained {tr.mean():.4f} opt {a['optimum_s0']:.4f} d={diffs[-1]:+.4f} | cos tr {tc.mean():.4f} opt {a['optimum_cos_s0']:.4f} d={cdiffs[-1]:+.4f} | opt_s1 {a.get('optimum_s1','-')}", json.dumps(extra)[:300])
    print(f"   per-split |d| max {np.abs(diffs).max():.4f} min {np.abs(diffs).min():.4f}; mean-over-splits d {np.mean(diffs):+.4f}; cos |d| max {np.abs(cdiffs).max():.4f}; seed sd max {max(sds):.5f}")
