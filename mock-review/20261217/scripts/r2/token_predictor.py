"""R2 check: does a trivial covariate (expected tokens of a lowest-bin node under the Fig. 2(c) walk protocol)
order the six networks' low-degree shortfall? Protocol: 10 walks x 80 tokens from every node (uniform starts),
so a degree-k node gets ~10 start tokens + ~790 k/<k> later tokens (stationary approximation).
<k>: exact from split.json/known counts where committed; bin-based approximation otherwise (flagged)."""
import json, numpy as np
from scipy.stats import spearmanr
W='<scratch>/round/wt/results/'
r=json.load(open(W+'paper_figs/fig2_ratios.json'))
kbar={'BlogCatalog':2*333983/10312,'wiki-Vote':2*100736/7066,'ca-AstroPh':2*196972/17903}
for name,f in (('Cora','subelj-cora-cora'),('AS Internet','as-22july06'),('Bitcoin OTC','bitcoinotc')):
    d=json.load(open(W+f'linkpred_pilot/{f}/compare.json')); kbar[name]=sum(a*b for a,b in zip(d['nodes'],d['degree']))/sum(d['nodes'])
rows=[]
for name,v in r.items():
    k1=v['degree'][0]; tok=10+790*k1/kbar[name]
    rows.append((name,kbar[name],tok,v['ratio'][0],v['start_gap']))
    print(f'{name:12s} <k>~{kbar[name]:5.1f}  tokens(deg-1 node)~{tok:6.0f}  lowest-bin ratio {v["ratio"][0]:.3f}  start gap {100*v["start_gap"]:.2f}%')
t=np.array([x[2] for x in rows]); q=np.array([x[3] for x in rows])
print('Spearman(tokens, lowest-bin ratio), 6 networks: %.2f'%spearmanr(t,q)[0])
m=np.array([x[0] not in ('Cora',) for x in rows])
print('  excluding Cora (optimum not accepted, shortfall at every degree): %.2f (n=%d)'%(spearmanr(t[m],q[m])[0],m.sum()))
m2=np.array([x[4]<=0.005 for x in rows])
print('  accepted optima only: %.2f (n=%d)'%(spearmanr(t[m2],q[m2])[0],m2.sum()), [x[0] for x,mm in zip(rows,m2) if mm])
