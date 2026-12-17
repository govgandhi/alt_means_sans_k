"""Fig. 2(c): per-network min/max trained/optimal ratio, bins < 30 nodes, solver-start gap (results/paper_figs/fig2_ratios.json)."""
import json
d=json.load(open("<scratch>/round/wt/results/paper_figs/fig2_ratios.json"))
for k,v in d.items():
    r=v['ratio']; n=v['nodes']
    print(f"{k:12s} seeds={v['seeds']} start_gap={100*v['start_gap']:.2f}% lowest_bin={r[0]:.3f} min={min(r):.4f} max={max(r):.4f} max|r-1|={100*max(abs(x-1) for x in r):.1f}% thin_bins(<30)={[i for i,x in enumerate(n) if x<30]}")
