"""Fig. 1 runs before and after the walk-start switch (analysis/walk_starts_uniform_spec.md, Part 1).

Old: archive/walk_starts_degree_2026-12-10/results/step0/runs{,_fresh} (starts in proportion to degree / strength).
New: results/step0/runs{,_fresh} (10 walks from every node; cluster runs of scripts/step0/run_fig1_cluster.sh).
Series (5 seeds each): blog A, B, SW; real A, B; ba A, B, SW (reused corpus, Fig. 1(c)); fresh ba A, B, SW
(Fig. 2(a)); and text A, B, SW, which has no walks: laptop runs (archive/fig1_laptop_runs_2026-12-17) against the
cluster runs, so its change is the machine (BLAS) alone.
Per series and degree bin (Fig. 1's binning: 4 log bins per decade, >= 10 nodes in every seed): node count and
balanced-norm median over nodes, averaged over seeds, old and new side by side; also the mean-normalized value
Fig. 1 plots (norm / mean norm of the run).
Output: results/step0/compare_walk_starts.json; printed table.
Run: .venv/bin/python -I scripts/step0/compare_walk_starts.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "archive/walk_starts_degree_2026-12-10/results/step0/runs"
NEW = ROOT / "results/step0/runs"
LAPTOP = ROOT / "archive/fig1_laptop_runs_2026-12-17/results/step0/runs"
FRESH = "results/step0/runs_fresh"
SERIES = ([(OLD, NEW, c, k, f"{c}_{k}") for c, k in [("blog", "A"), ("blog", "B"), ("blog", "SW"), ("real", "A"), ("real", "B"),
                                                       ("ba", "A"), ("ba", "B"), ("ba", "SW")]]
          + [(ROOT / "archive/walk_starts_degree_2026-12-10" / FRESH, ROOT / FRESH, "ba", k, f"fresh_ba_{k}") for k in ("A", "B", "SW")]
          + [(LAPTOP, NEW, "text", k, f"text_{k}_laptop_vs_cluster") for k in ("A", "B", "SW")])


def binned(folder: Path, corpus: str, column: str) -> dict:
    runs = [np.load(folder / f"{corpus}_{column}_s{s}.npz") for s in range(5)]
    lo = min(r["x"].min() for r in runs)
    hi = max(r["x"].max() for r in runs)
    edges = 10 ** np.arange(np.floor(np.log10(lo) * 4) / 4, np.log10(hi) + 0.25, 0.25)
    out = {}
    for b in range(len(edges) - 1):
        per = []
        for r in runs:
            x, y = r["x"], r["balanced_norm"]
            sel = (x >= edges[b]) & (x < edges[b + 1])
            per.append((sel.sum(), np.median(y[sel]) if sel.any() else np.nan, np.median(y[sel] / y.mean()) if sel.any() else np.nan))
        n = [p[0] for p in per]
        if min(n) >= 10:
            out[f"{edges[b]:.3g}-{edges[b + 1]:.3g}"] = dict(nodes=int(np.mean(n)), median=float(np.mean([p[1] for p in per])),
                                                             normalized=float(np.mean([p[2] for p in per])))
    return out


def main() -> None:
    report = {}
    for old_dir, new_dir, corpus, column, name in SERIES:
        old, new = binned(old_dir, corpus, column), binned(new_dir, corpus, column)
        rows = {}
        print(f"\n{name}: bin | nodes old/new | median old -> new | norm/mean old -> new")
        for k in sorted(set(old) | set(new), key=lambda s: float(s.split("-")[0])):
            o, n = old.get(k), new.get(k)
            rows[k] = dict(old=o, new=n)
            f = lambda d, key: f"{d[key]:.3f}" if d else "  -  "  # noqa: E731
            print(f"  {k:>12} | {o['nodes'] if o else '-':>5}/{n['nodes'] if n else '-':<5} | "
                  f"{f(o, 'median')} -> {f(n, 'median')} | {f(o, 'normalized')} -> {f(n, 'normalized')}")
        report[name] = rows
    path = ROOT / "results/step0/compare_walk_starts.json"
    path.write_text(json.dumps(report, indent=1))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
