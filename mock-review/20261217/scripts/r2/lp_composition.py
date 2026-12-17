"""R2 check: how many link-prediction test pairs touch low-degree nodes (where trained norms fall short)?
Simulates the BlogCatalog 12-02 protocol: random spanning tree kept, 10% of edges held out from the rest,
one degree-corrected negative per held-out edge (endpoints drawn in proportion to training degree; reject
edges of the full graph, self-pairs). Also the 25% variant. Reads BlogCatalog.mat read-only."""
import sys, numpy as np, scipy.io as sio, scipy.sparse as sp
from scipy.sparse.csgraph import minimum_spanning_tree
A=sio.loadmat(sys.argv[1])['network']
A=sp.csr_matrix(A); A=((A+A.T)>0).astype(np.int8); A.setdiag(0); A.eliminate_zeros()
n=A.shape[0]; k=np.asarray(A.sum(1)).ravel()
print('nodes',n,'edges',A.nnz//2,'mean degree %.1f'%k.mean())
iu=sp.triu(A,1).tocoo(); E=np.c_[iu.row,iu.col]; m=len(E)
for frac in (0.10,0.25):
  out=[]
  for seed in range(3):
    rng=np.random.default_rng(seed)
    W=sp.coo_matrix((rng.random(m)+1e-9,(E[:,0],E[:,1])),shape=(n,n))
    T=minimum_spanning_tree(W).tocoo(); tkeys=set((np.minimum(T.row,T.col)*n+np.maximum(T.row,T.col)).tolist())
    keys=E[:,0]*n+E[:,1]; nontree=np.array([x not in tkeys for x in keys.tolist()])
    cand=np.flatnonzero(nontree); test=rng.choice(cand,size=int(frac*m),replace=False)
    mask=np.ones(m,bool); mask[test]=False
    Et=E[mask]; kt=np.bincount(Et.ravel(),minlength=n)
    pos=E[test]
    p=kt/kt.sum(); full=set(keys.tolist()); neg=[]
    while len(neg)<len(pos):
        a=rng.choice(n,size=2*len(pos),p=p); b=rng.choice(n,size=2*len(pos),p=p)
        for x,y in zip(a,b):
            if x==y: continue
            kk=min(x,y)*n+max(x,y)
            if kk in full: continue
            neg.append((x,y))
            if len(neg)>=len(pos): break
    neg=np.array(neg)
    def share(P,th): mn=np.minimum(kt[P[:,0]],kt[P[:,1]]); return (mn<=th).mean()
    res=[share(pos,10),share(neg,10),share(pos,4),share(neg,4),(kt[pos.ravel()]<=10).mean(),(kt<=10).mean(),(kt<=4).mean(), (kt[np.r_[pos.ravel(),neg.ravel()]]==1).mean()]
    out.append(res)
  o=np.array(out).mean(0)
  print(f'held-out {int(frac*100)}%: share of positives with min train-degree<=10: {o[0]:.3f}; negatives: {o[1]:.3f}; <=4: pos {o[2]:.3f} neg {o[3]:.3f}')
  print(f'   endpoint slots of positives with degree<=10: {o[4]:.3f}; share of NODES with train-degree<=10: {o[5]:.3f}; <=4: {o[6]:.3f}; slots at degree 1: {o[7]:.4f}')
