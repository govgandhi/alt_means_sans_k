"""R2 demo: balanced norms are not local. Change only some rows of the score matrix M = U V^T (here: scale the
score rows of 5% 'hub' nodes by 1.2, leaving every other node's scores exactly unchanged) and measure how much
the balanced norms of the untouched nodes move. Also: change only the context side (a few columns)."""
import numpy as np
rng=np.random.default_rng(0); n,d=2000,32
# heterogeneous rows, like degree-dependent norms
scale=np.exp(rng.normal(0,0.5,n))[:,None]
U=rng.normal(size=(n,d))*scale; V=rng.normal(size=(n,d))*scale
def bal_norm(U,V):
    qu,ru=np.linalg.qr(U); _,rv=np.linalg.qr(V); a,s,_=np.linalg.svd(ru@rv.T); return np.linalg.norm(qu@a*np.sqrt(s),axis=1)
b0=bal_norm(U,V)
hub=np.argsort(-scale.ravel())[:n//20]; rest=np.setdiff1d(np.arange(n),hub)
U2=U.copy(); U2[hub]*=1.2            # rows of M for hubs x1.2; rows of every other node identical
b1=bal_norm(U2,V)
r=b1[rest]/b0[rest]
print('scores of non-hub nodes unchanged (max |dM| on their rows): %.1e'%np.abs((U2[rest]-U[rest])@V.T).max())
print('their balanced norms change by: median %.3f%%, max %.3f%%'%(100*np.median(np.abs(r-1)),100*np.abs(r-1).max()))
V2=V.copy(); V2[hub]*=1.5            # context side only: every row of M changes in the hub columns
b2=bal_norm(U,V2); r2=b2[rest]/b0[rest]
print('context-side change on 5%% of columns: non-hub balanced norms change median %.2f%%, max %.2f%%'%(100*np.median(np.abs(r2-1)),100*np.abs(r2-1).max()))
