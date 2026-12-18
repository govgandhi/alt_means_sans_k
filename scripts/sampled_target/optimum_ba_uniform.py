"""Expected-BA optima under uniform walk starts (analysis/walk_starts_uniform_spec.md, Part 2), for Fig. 1(c).

Inputs: results/expected_graph/ba_s{S}/{defaults,murray,sw}/seed{S}/{setup.npz,opt_s{0,1,2}.npz,stats.json,accepted.flag}
        (blog.py optimum on the expected graph of BA seed S, uniform starts, Gensim's tables from that seed's corpus;
        synced from the cluster work dir).
Output: results/step0/optimum_ba_uniform.json
  settings[A|B|SW].runs[seed]: degree, norm.gensim (balanced norm per node, start with the lowest final loss),
    accepted, start spread; settings[...].bins: per-seed bin medians on Fig. 1's log bins with node counts, and the
    max/min ratio of bin medians (spec: E3 is reported as computed, not assumed).
  qiu_level: sqrt(log 5), Qiu et al.'s full-rank level for k = 5, unchanged from optimum_ba.py.
Run: python3 scripts/sampled_target/optimum_ba_uniform.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/paper_figs")]
from style import log_bins  # noqa: E402

SRC = ROOT / "results/expected_graph"
OUT = ROOT / "results/step0/optimum_ba_uniform.json"
SETTINGS = {"A": "defaults", "B": "murray", "SW": "sw"}
SEEDS = range(5)


def balanced(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    qu, ru = np.linalg.qr(U)
    _, rv = np.linalg.qr(V)
    a, s, _ = np.linalg.svd(ru @ rv.T)
    return np.linalg.norm(qu @ a * np.sqrt(s), axis=1)


def one(col: str, seed: int) -> dict:
    o = SRC / f"ba_s{seed}" / SETTINGS[col] / f"seed{seed}"
    starts = [np.load(f, allow_pickle=True) for f in sorted(o.glob("opt_s*.npz"))]
    loss = [float(z["hist"][-1][2]) for z in starts]
    best = starts[int(np.argmin(loss))]
    stats = json.loads((o / "stats.json").read_text())
    return {"seed": seed, "degree": np.load(o / "setup.npz")["degree"].tolist(),
            "norm": {"gensim": balanced(best["U"], best["V"]).tolist()},
            "accepted": (o / "accepted.flag").exists(), "final_loss": loss,
            "start_bin_median_spread": stats["start_bin_median_spread"]}


def bins(runs: list[dict]) -> dict:
    edges = log_bins(np.concatenate([r["degree"] for r in runs]))
    per = []
    for r in runs:
        d, y = np.array(r["degree"]), np.array(r["norm"]["gensim"])
        idx = np.digitize(d, edges)
        per.append({int(b): (float(np.median(y[idx == b])), int((idx == b).sum()), float(d[idx == b].min()), float(d[idx == b].max()))
                    for b in np.unique(idx)})
    table = [{"bin": b, "degree_range": [min(p[b][2] for p in per if b in p), max(p[b][3] for p in per if b in p)],
              "median_per_seed": [p[b][0] if b in p else None for p in per], "nodes_per_seed": [p[b][1] if b in p else 0 for p in per]}
             for b in sorted(set().union(*per))]
    ratios = [max(v[0] for v in p.values()) / min(v[0] for v in p.values()) for p in per]
    return {"table": table, "max_over_min_bin_median_per_seed": ratios}


def main() -> None:
    res = {"walk_starts": "uniform (10 per node)", "k": 5, "qiu_level": float(np.sqrt(np.log(5))), "settings": {}}
    for col in SETTINGS:
        runs = [one(col, s) for s in SEEDS]
        res["settings"][col] = {"runs": runs, "bins": bins(runs),
                                "level_mean": {"gensim": float(np.mean([np.mean(r["norm"]["gensim"]) for r in runs]))}}
        b = res["settings"][col]["bins"]
        print(col, "accepted", all(r["accepted"] for r in runs), "mean norm", round(res["settings"][col]["level_mean"]["gensim"], 4),
              "max/min bin median", [round(x, 4) for x in b["max_over_min_bin_median_per_seed"]])
        for t in b["table"]:
            print(f"   deg {t['degree_range'][0]:6.0f}-{t['degree_range'][1]:6.0f}  median {np.mean([m for m in t['median_per_seed'] if m]):.4f}  nodes {t['nodes_per_seed']}")
    OUT.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
