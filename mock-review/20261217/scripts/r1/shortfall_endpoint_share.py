"""Per network in Fig. 2(c): node share and approximate link-prediction endpoint share of bins whose trained/optimal
ratio is below 0.95 (bin-centre degree x node count; endpoints drawn with probability ~ degree).
Run: python3 -I shortfall_endpoint_share.py WORKTREE/results/paper_figs/fig2_ratios.json
"""
import json
import sys

d = json.load(open(sys.argv[1]))
for g, v in d.items():
    k, n, r = v["degree"], v["nodes"], v["ratio"]
    tot = sum(a * b for a, b in zip(k, n))
    low = sum(a * b for a, b, c in zip(k, n, r) if c < 0.95)
    nodes = sum(b for b, c in zip(n, r) if c < 0.95) / sum(n)
    print(f"{g}: node share {nodes:.2f}, endpoint share ~{low / tot:.3f}")
