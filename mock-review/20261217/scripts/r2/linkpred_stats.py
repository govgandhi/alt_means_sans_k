"""R2 check: link-prediction AUC differences, seed SDs, resolution rule from analysis/linkpred_design.md."""
import json, numpy as np
W='<scratch>/round/wt/results/linkpred_pilot/'
G={'BlogCatalog':'BlogCatalog-1202','wiki-Vote':'wiki-Vote','ca-AstroPh':'ca-AstroPh','Cora':'subelj-cora-cora'}
allsd=[]
for name,f in G.items():
    d=json.load(open(W+f+'/auc.json'))
    print('==',name)
    for score,tag in (('','dot'),('cos_','cos')):
        diffs=[];rel=[]
        for sp in sorted(d):
            a=d[sp]['auc']
            tr=np.array([a[f'trained_{score}s{s}'] for s in range(5)])
            op=np.array([v for k,v in a.items() if k.startswith(f'optimum_{score}s')])
            op0=a[f'optimum_{score}s0']
            sd=tr.std(ddof=1); allsd.append(sd)
            diff=op.mean()-tr.mean(); diffs.append(diff)
            # error-rate reduction
            rel.append(diff/(1-tr.mean()))
            print(f'  {tag} {sp}: trained {tr.mean():.4f} sd {sd:.5f} | opt(mean of {len(op)} starts) {op.mean():.4f} start0 {op0:.4f} | diff {diff:+.4f} ({diff/sd:+.1f} sd) | PA {a["PA"]:.3f} CN {a["CN"]:.3f} | start_gap {d[sp]["optimum_start_gap"]:.4f}')
        diffs=np.array(diffs)
        print(f'  {tag}: diff range {diffs.min():+.4f}..{diffs.max():+.4f}; same sign all splits: {np.all(diffs>0) or np.all(diffs<0)}; relative error reduction {np.round(100*np.array(rel),1).tolist()} %')
print('max trained seed sd over all graphs/splits/scores', max(allsd))

print('\n== split-level paired differences (unit = split; n=3; t_{0.975,2}=4.303), optimum = mean of starts')
from math import sqrt
for name,f in G.items():
    d=json.load(open(W+f+'/auc.json'))
    for score,tag in (('','dot'),('cos_','cos')):
        diffs=[]
        for sp in sorted(d):
            a=d[sp]['auc']
            tr=np.mean([a[f'trained_{score}s{s}'] for s in range(5)]); op=np.mean([v for k,v in a.items() if k.startswith(f'optimum_{score}s')])
            diffs.append(op-tr)
        m=np.mean(diffs); s=np.std(diffs,ddof=1); h=4.303*s/sqrt(3)
        print(f'  {name:12s} {tag}: mean diff {m:+.4f}, 95% CI [{m-h:+.4f}, {m+h:+.4f}]; inside +-0.005 equivalence margin: {(m-h>-0.005) and (m+h<0.005)}')
