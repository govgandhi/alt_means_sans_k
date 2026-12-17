"""R2 check: reproduce Fig. 1(c)/2(a) numbers from committed step0 npz + optimum_ba.json (read-only)."""
import json, numpy as np
from scipy.stats import spearmanr
W='<scratch>/round/wt/'
opt=json.load(open(W+'results/step0/optimum_ba.json'))
MIN=10
def log_bins(x):
    lo,hi=np.floor(np.log10(x.min())*4)/4,np.ceil(np.log10(x.max())*4)/4
    return 10**np.arange(lo,hi+0.25,0.25)
def seed_bins(values):
    edges=log_bins(np.concatenate([x for x,_ in values])); per=[]
    for x,y in values:
        idx=np.digitize(x,edges)
        per.append({b:(y[idx==b].mean(),(idx==b).sum(),np.log(x[idx==b]).mean(), y[idx==b].std(ddof=1)/np.sqrt((idx==b).sum()) if (idx==b).sum()>1 else np.nan) for b in np.unique(idx)})
    keep=sorted(b for b in per[0] if all(b in s and s[b][1]>=MIN for s in per))
    st=np.array([[s[b] for b in keep] for s in per])
    m=st[...,0]; se=m.std(0,ddof=1)/np.sqrt(len(m))
    return np.exp(st[...,2].mean(0)),m.mean(0),se,st[...,1].min(0),st[...,3].mean(0), m
print('== optimum levels (Fig1c caption: 1.304, 1.259, 1.275; seed range <0.002)')
for c in 'A B SW'.split():
    lv=[r['level']['gensim'] for r in opt['settings'][c]['runs']]
    print(c, 'mean %.4f'%np.mean(lv), 'range %.5f'%(max(lv)-min(lv)), 'score_range', [np.round(r['score_range_gensim'],3).tolist() for r in opt['settings'][c]['runs']][:2])
print('qiu', opt['qiu_level'], np.sqrt(np.log(5)))
for folder,tag in (('results/step0/runs','reused'),('results/step0/runs_fresh','fresh')):
    print('==',tag)
    for c in 'A B SW'.split():
        runs=[np.load(W+folder+f'/ba_{c}_s{s}.npz') for s in range(5)]
        x,m,se,n,node_se,per=seed_bins([(r['x'].astype(float),r['balanced_norm']) for r in runs])
        lvl=opt['settings'][c]['level_mean']['gensim']
        ex=m/lvl-1
        print(c,'deg',np.round(x,1).tolist())
        print('   n(min over seeds)',n.astype(int).tolist())
        print('   excess %',np.round(100*ex,1).tolist(),' seed-se',np.round(se,4).tolist(),' mean node-SE within bin',np.round(node_se,4).tolist())
        print('   all bins above optimum in every seed:', bool((per>lvl).all()), ' min per-seed excess %.3f'%(per/lvl-1).min())
        # spread of per-seed excess at top bin
        print('   per-seed top-bin norm',np.round(per[:,-1],3).tolist(),' per-seed peak bin idx',per.argmax(1).tolist())
        if tag=='reused':
            rho=[spearmanr(r['x'],r['balanced_norm'])[0] for r in runs]
            print('   spearman(degree,norm) per seed',np.round(rho,3).tolist())
