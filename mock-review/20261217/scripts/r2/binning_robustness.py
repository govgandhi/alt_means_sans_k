"""R2 check: is the Fig. 1 curve shape robust to binning? Uses committed results/step0/runs (balanced norms, 5 seeds).
For each series: bin counts at the ends; peak location (frequency) under 3/4/6 bins per decade and two edge offsets;
bin-free check: Spearman(norm, freq) below and above the peak (pooled over seeds, nodes), and a seed-level
peak from a running median of >=51 nodes."""
import numpy as np
from scipy.stats import spearmanr
W='<scratch>/round/wt/results/step0/runs/'
def bins(x,per,off):
    lo=np.floor(np.log10(x.min())*per)/per-off/per; hi=np.ceil(np.log10(x.max())*per)/per+1/per
    return 10**np.arange(lo,hi+1e-9,1/per)
def seedcurve(vals,per,off,MIN=10):
    e=bins(np.concatenate([x for x,_ in vals]),per,off); P=[]
    for x,y in vals:
        idx=np.digitize(x,e); P.append({b:(y[idx==b].mean(),(idx==b).sum(),np.exp(np.log(x[idx==b]).mean())) for b in np.unique(idx)})
    keep=sorted(b for b in P[0] if all(b in s and s[b][1]>=MIN for s in P))
    m=np.array([[s[b][0] for b in keep] for s in P]); n=np.array([[s[b][1] for b in keep] for s in P]).min(0)
    xx=np.array([[s[b][2] for b in keep] for s in P]).mean(0)
    return xx,m,n
for corpus in ('real','text','blog','ba'):
    for col in ('A','B','SW'):
        try: runs=[np.load(W+f'{corpus}_{col}_s{s}.npz') for s in range(5)]
        except FileNotFoundError: continue
        vals=[(r['x'].astype(float), r['balanced_norm']/(1 if corpus=='ba' else r['balanced_norm'].mean())) for r in runs]
        xx,m,n=seedcurve(vals,4,0)
        pk=[xx[i] for i in m.argmax(1)]
        out=[]
        for per in (3,4,6):
            for off in (0,0.5):
                x2,m2,_=seedcurve(vals,per,off); out.append(round(float(x2[m2.mean(0).argmax()]),1))
        # running median per seed (>=51 nodes, frequency order)
        rpk=[]
        for x,y in vals:
            o=np.argsort(x,kind='stable'); xs,ys=x[o],y[o]; g=len(xs)//51
            med=[np.median(ys[i*51:(i+1)*51]) for i in range(g)]; xm=[np.median(xs[i*51:(i+1)*51]) for i in range(g)]
            rpk.append(xm[int(np.argmax(med))])
        x0,y0=vals[0]; p=np.median(pk)
        lo=x0<=p; hi=x0>p
        rlo=spearmanr(x0[lo],y0[lo])[0] if lo.sum()>5 else np.nan; rhi=spearmanr(x0[hi],y0[hi])[0] if hi.sum()>5 else np.nan
        print(f'{corpus}_{col}: nodes {len(x0)}; bins {len(xx)}; n first/last bins {n[:2].tolist()} .. {n[-2:].tolist()}; '
              f'peak x per seed {np.round(pk,1).tolist()}; peak x under (3,4,6 bins/dec x 2 offsets) {out}; running-median peak per seed {np.round(rpk,0).tolist()}; '
              f'seed0 Spearman below peak {rlo:+.2f} (n={lo.sum()}), above {rhi:+.2f} (n={hi.sum()})')
