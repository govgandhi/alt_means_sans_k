# Check: rank-d optimum of the SGNS loss; two nodes with identical context distribution but different frequency get identical center vectors.
import numpy as np, scipy.optimize as so
rng=np.random.default_rng(1); n,d,k=30,4,5
p=rng.dirichlet(np.ones(n),size=n); p[1]=p[0]           # nodes 0,1 same contexts
S=rng.uniform(1,10,n); S[1]=20*S[0]                      # node 1 twenty times as frequent
q=rng.dirichlet(np.ones(n))
J=S[:,None]*p; N=k*q[None,:]*(S[:,None]-J)
def f(z):
    U=z[:n*d].reshape(n,d); V=z[n*d:].reshape(n,d); X=U@V.T
    sp=lambda t: np.logaddexp(0,-t)
    L=(J*sp(X)+N*sp(-X)).sum(); s=1/(1+np.exp(-X)); G=-J*(1-s)+N*s
    return L,np.concatenate([(G@V).ravel(),(G.T@U).ravel()])
r=so.minimize(f,rng.normal(scale=.1,size=2*n*d),jac=True,method='L-BFGS-B',options={'maxiter':20000,'gtol':1e-10})
U=r.x[:n*d].reshape(n,d); V=r.x[n*d:].reshape(n,d); M=U@V.T
w,s_,zt=np.linalg.svd(M); Ub=w[:,:d]*np.sqrt(s_[:d])
print("score rows 0,1 max diff:",np.abs(M[0]-M[1]).max(), "| balanced norms:",np.linalg.norm(Ub[0]),np.linalg.norm(Ub[1]))
