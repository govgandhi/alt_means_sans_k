"""R2 number tracing from committed JSON outputs (read-only). Prints the values used in the report's table."""
import json, numpy as np
W='<scratch>/round/wt/results/'
L=lambda p: json.load(open(W+p))
r=L('paper_figs/fig2_ratios.json')
for k,v in r.items():
    a=np.array(v['ratio']); print(f'fig2c {k:12s} lowest {a[0]:.3f} min {a.min():.4f} max {a.max():.4f} max|r-1| {np.abs(a-1).max():.4f} nodes first/last {v["nodes"][0]}/{v["nodes"][-1]} gap {100*v["start_gap"]:.2f}% seeds {v["seeds"]}')
f=L('overnight/fig2_numbers.json')
for w,v in f.items(): print(f'fig2b w{w}: start spread {100*v["start_spread"]:.3f}%; lowest-bin ratio by epoch', {e:round(x["r_lowest_bin"],3) for e,x in v['epochs'].items()}, 'r_max', {e:round(x["r_max"],3) for e,x in v['epochs'].items()}, 'se_max', {e:round(x["se_max"],4) for e,x in v['epochs'].items()})
print('D (neg weight below -6):', {k:v for k,v in L('overnight/rules.json')['D'].items()})
t=L('sampled_target/blog/defaults/t1.json')
print('t1: at P* mean_z2 %.3f R1 %s; at Pg (rule R1 is defined here) mean_z2 %.3f R1 %s cos %.3f; R2 %s formula max %.3f measured max %.3f; ratio %.4f'%(t['opt']['mean_z2'],t['opt']['R1_pass'],t['gensim']['mean_z2'],t['gensim']['R1_pass'],t['gensim']['cosine_U'],t['opt']['R2_pass'],t['opt']['delta_formula']['max_abs'],t['opt']['delta_measured']['max_abs'],t['update_norm_opt_over_gensim']))
s=L('sampled_target/step1/N10000/step1.json'); print('step1 C2 bin %.5f per-node max %.4f; C3 pos %.2e neg %.2e'%(s['C2']['max_bin_median_diff'],s['C2']['per_node_max'],s['C3']['pos_below_m6'],s['C3']['neg_above_6']))
for p in ('stage0','defaults'):
    d=L(f'sampled_target/{p}/loss_check.json')['sets']
    print('loss check',p,{k:(round(100*abs(v['rel_diff']),4),round(v['diff_in_se'],2)) for k,v in d.items()})
rb=L('paper_figs/raw_vs_balanced.json'); print('raw vs balanced spearman %.4f-%.4f, ratio_min %.3f'%(min(v['spearman'] for v in rb.values()),max(v['spearman'] for v in rb.values()),min(v['ratio_min'] for v in rb.values())), 'peak-bin mismatch:',[k for k,v in rb.items() if not v['same_peak_bin_all_seeds']])
import glob
blogB=[np.load(f) for f in sorted(glob.glob(W+'step0/runs/blog_B_s*.npz'))] if False else None
