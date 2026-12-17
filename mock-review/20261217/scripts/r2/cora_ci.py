import json, numpy as np
from math import sqrt
d=json.load(open('<scratch>/round/wt/results/linkpred_pilot/subelj-cora-cora/auc.json'))
diffs=[]
for sp in sorted(d):
    a=d[sp]['auc']; diffs.append(np.mean([v for k,v in a.items() if k.startswith('optimum_cos_s')])-np.mean([a[f'trained_cos_s{s}'] for s in range(5)]))
m=np.mean(diffs); h=4.303*np.std(diffs,ddof=1)/sqrt(3); print(diffs, m-h, m+h)
