"""Max s.e. over seeds per series of Fig. 1 (step0 runs), vs marker half-size in data units (2.8 pt marker)."""
import numpy as np, glob
R="<scratch>/round/wt/results/step0/runs/"
def log_bins(x):
    lo,hi=np.floor(np.log10(x.min())*4)/4,np.ceil(np.log10(x.max())*4)/4
    return 10**np.arange(lo,hi+0.25,0.25)
def seed_bins(vals):
    edges=log_bins(np.concatenate([x for x,_ in vals])); per=[]
    for x,y in vals:
        idx=np.digitize(x,edges); per.append({b:(y[idx==b].mean(),(idx==b).sum()) for b in np.unique(idx)})
    keep=sorted(b for b in per[0] if all(b in s and s[b][1]>=10 for s in per))
    m=np.array([[s[b][0] for b in keep] for s in per]); n=np.array([[s[b][1] for b in keep] for s in per]).min(0)
    return m.mean(0), m.std(0,ddof=1)/np.sqrt(len(m)), n
# axis span (data units) / axis height (pt) from the rendered figure: (a) 0.55-1.95 ~118pt; (b) 0.5-1.55 ~118pt; (c) 1.22-3.05 ~118pt
span={"real":1.4,"text":1.4,"blog":1.05,"ba":1.83}
for k in ["real_A","text_A","blog_A","blog_B","blog_SW","ba_A","ba_B","ba_SW"]:
    c,col=k.split("_"); norm = c!="ba"
    vals=[]
    for p in sorted(glob.glob(R+k+"_s*.npz")):
        r=np.load(p); y=r["balanced_norm"]; vals.append((r["x"].astype(float), y/y.mean() if norm else y))
    m,se,n=seed_bins(vals)
    half=1.4*span[c]/118
    print(f"{k:8s} bins={len(m)} max_se={se.max():.4f} marker_half={half:.4f} bins_with_se>half={(se>half).sum()} thin(<30)={(n<30).sum()}")
