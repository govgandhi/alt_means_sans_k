"""R3 check: recompute the step-0 entries of results/paper_figs/raw_vs_balanced.json from committed runs.
The link-prediction and Fig. 2 entries need gitignored .npz files and cannot be recomputed from the archive."""
import json, sys
from pathlib import Path
import numpy as np
M = Path(sys.argv[1]); W = Path(sys.argv[2])
sys.dont_write_bytecode = True
sys.path.insert(0, str(M / "scripts/paper_figs"))
from raw_vs_balanced import summary  # noqa: E402
ref = json.loads((W / "results/paper_figs/raw_vs_balanced.json").read_text())
worst = 0.0
for corpus, name in (("real", "organizations"), ("text", "hep-th"), ("blog", "BlogCatalog")):
    for col in ("A", "B", "SW"):
        runs = [np.load(p) for p in sorted((W / "results/step0/runs").glob(f"{corpus}_{col}_s*.npz"))]
        if not runs:
            continue
        s = summary([(r["x"].astype(float), r["raw_norm"], r["balanced_norm"]) for r in runs])
        r = ref[f"{name} {col}"]
        d = max(abs(s[k] - r[k]) for k in ("spearman", "ratio_min", "ratio_max"))
        worst = max(worst, d)
        print(f"{name} {col}: max |diff| vs committed {d:.2e}; same_peak {s['same_peak_bin_all_seeds']} vs {r['same_peak_bin_all_seeds']}")
missing = [k for k in ref if not any(k.startswith(n) for n in ("organizations", "hep-th", "BlogCatalog A", "BlogCatalog B", "BlogCatalog SW"))]
print("not recomputable from committed files:", missing, "| worst diff", worst)
