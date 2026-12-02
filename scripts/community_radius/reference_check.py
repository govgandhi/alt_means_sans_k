"""Check direct nonbacktracking spectral recovery and BP convergence on the primary graphs."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs, eigsh
from threadpoolctl import threadpool_limits

from data import CELLS, graph
from readout import degree_groups, metric
from run import OUT


def reference(args):
    cell,seed=args
    with threadpool_limits(limits=1):
        a,y,theta,_=graph(cell,seed)
        n=len(y)
        degree=np.diff(a.indptr)
        high,_=degree_groups(degree)
        # Ihara–Bass companion. Elimination gives (l²I-lA+D-I)v=0.
        nb=sparse.bmat([[a,sparse.diags(1-degree)],[sparse.eye(n),None]],format="csr")
        v0=np.random.default_rng(802).normal(size=2*n)
        vals,vec=eigs(nb,k=3,which="LR",v0=v0,tol=1e-7,maxiter=10000)
        idx=np.argsort(vals.real)[-2]
        eig_imag=abs(float(vals[idx].imag))
        v=vec[n:,idx]
        v=(v*np.exp(-1j*np.angle(v[np.abs(v).argmax()]))).real
        nb_score=metric(y,(v>0).astype(int),high)["esim"]
        r=np.sqrt(degree.dot(degree-1)/degree.sum())
        h=sparse.diags(degree+r*r-1)-r*a
        vals,vec=eigsh(h,k=2,which="SA",v0=np.random.default_rng(193).normal(size=n),tol=1e-7)
        v=vec[:,np.argsort(vals)[1]]
        i,j=a.nonzero()
        rev=np.searchsorted(i.astype(np.int64)*n+j,j.astype(np.int64)*n+i)
        field=v*.05/v.std()
        messages=field[i].copy()
        channel=cell.signal/np.sqrt(cell.degree)
        iterations = 0
        for damping, limit in ((.35, 3000), (.1, 12000)):
            for _ in range(limit):
                incoming = 2*np.arctanh(channel*np.tanh(messages[rev]/2))
                field_new = np.bincount(i, incoming, minlength=n) - theta*(
                    2*cell.signal*np.sqrt(cell.degree)*np.dot(theta, np.tanh(field/2))/cell.n)
                delta = field_new[i] - incoming - messages
                change = float(np.max(abs(delta)))
                messages += damping*delta
                field += damping*(field_new-field)
                iterations += 1
                if change < 1e-7:
                    break
            if change<1e-7:
                break
        return {"cell":cell.name,"seed":seed,"nonbacktracking":nb_score,"nb_imag":eig_imag,
                "bp":metric(y,(field>0).astype(int),high)["esim"],"bp_iterations":iterations,
                "bp_damping":damping,"bp_change":change}


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(reference,[(c,s) for c in CELLS[:2] for s in range(20)]))
    (OUT/"sparse_references.json").write_text(json.dumps(rows,indent=1)+"\n")
    print("Primary reference checks",len(rows),"max BP residual",max(r["bp_change"] for r in rows))
