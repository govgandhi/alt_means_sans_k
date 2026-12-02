"""Sparse graph benchmarks and a rank-matched empirical shifted-PMI baseline."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from sklearn.utils.extmath import randomized_svd

from readout import degree_groups, metric, two_means


def graph_baselines(adj, y, theta, cell, anchors):
    degree = np.diff(adj.indptr)
    high, _ = degree_groups(degree)
    n = len(y)
    r = np.sqrt(degree.dot(degree-1)/degree.sum())
    hessian = sparse.diags(degree+r*r-1) - r*adj
    start = np.random.default_rng(193).normal(size=n)
    val, vec = eigsh(hessian,k=2,which="SA",v0=start,tol=1e-7)
    v = vec[:,np.argsort(val)[1]]
    spectral = metric(y,(v>0).astype(int),high)
    # Two-group sparse BP with the known rates, degree propensities and graph-only initialization.
    i,j = adj.nonzero()
    rev = np.searchsorted(i.astype(np.int64)*n+j,j.astype(np.int64)*n+i)
    channel = cell.signal/np.sqrt(cell.degree)
    diff = 2*cell.signal*np.sqrt(cell.degree)
    field = v*0.05/v.std()
    messages = field[i].copy()
    change = np.inf
    for iteration in range(300):
        incoming = 2*np.arctanh(channel*np.tanh(messages[rev]*0.5))
        external = -diff*theta.dot(np.tanh(field*.5))/cell.n
        new_field = theta*external + np.bincount(i,incoming,minlength=n)
        new_messages = new_field[i]-incoming
        change = float(np.max(np.abs(new_messages-messages)))
        messages += .35*(new_messages-messages)
        field += .35*(new_field-field)
        if change < 1e-7:
            break
    return {"bethe_hessian":spectral, "bp":metric(y,(field>0).astype(int),high),
            "bp_iterations":iteration+1,"bp_final_change":change}


def matrix_baseline(pairs,q,y,degree,anchors):
    a,b = pairs[:,:2].T
    n = len(q)
    counts = sparse.coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)).tocsr().tocoo()
    exposure = np.bincount(a,minlength=n)
    counts.data = np.maximum(0,np.log(counts.data/(5*exposure[counts.row]*q[counts.col])))
    mat = counts.tocsr()
    u,s,_ = randomized_svd(mat,n_components=16,n_iter=7,random_state=613)
    return metric(y,two_means(u*np.sqrt(s),anchors),degree_groups(degree)[0])
