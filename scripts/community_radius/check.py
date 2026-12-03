"""Independent numerical, analytic, and decoder checks for the radius experiment."""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from data import CELLS, graph, tape, walks
from expectation import ExpectedObjective
from fit import RATE, Objective, initialize, pack
from readout import compare, starts, two_means
from run import OUT


def brute_value(x, pairs, mult, eta):
    w,c = x
    value = 0.
    for row, weights in zip(pairs,mult):
        i,*js = row
        z = c[js] @ w[i]
        target = np.zeros(len(js))
        target[0] = 1
        coeff = weights*expit(z)-target
        value += (weights*np.logaddexp(0,z)-target*z).sum()
        gw = coeff @ c[js]
        gc = np.zeros_like(c)
        np.add.at(gc,js,coeff[:,None]*w[i])
        value += eta/4*(gw@gw + (gc**2).sum())
    return value/len(pairs)


def numerical():
    rng = np.random.default_rng(815)
    n=3
    x=rng.normal(size=(2,n,16))*.3
    a,b=np.array([0,1,1,2]),np.array([1,0,2,1])
    q=np.array([.2,.3,.5])
    proposal = np.array([[1,2,2,0,1],[0,1,1,2,1],[1,2,2,2,1],[1,2,0,2,0]])
    pairs,mult = pack(a,b,proposal)
    obj=Objective(pairs,mult)
    value,g=obj.evaluate(x,RATE,True)
    np.testing.assert_allclose(value,brute_value(x,pairs,mult,RATE),rtol=1e-13)
    direction=rng.normal(size=x.shape)
    h=1e-5
    diff=(brute_value(x+h*direction,pairs,mult,RATE)-brute_value(x-h*direction,pairs,mult,RATE))/(2*h)
    empirical_error=abs(diff-(g*direction).sum()/n)
    assert empirical_error<1e-8
    # Exhaust all 3^5 equally indexed (nonuniformly weighted) negative tuples.
    counts=np.bincount(a*n+b,minlength=n*n).reshape(n,n)
    expected=ExpectedObjective(counts,q)
    dv,dg=expected.evaluate(x,RATE,True)
    val=0.
    grad=np.zeros_like(x)
    for seq in itertools.product(range(n),repeat=5):
        pr=np.prod(q[list(seq)])
        pairs,mult=pack(a,b,np.tile(seq,(len(a),1)))
        loss,gg=Objective(pairs,mult).evaluate(x,RATE,True)
        val+=pr*loss
        grad+=pr*gg
    expected_error=np.max(np.abs(dg-grad))
    np.testing.assert_allclose([dv],[val],atol=1e-12)
    np.testing.assert_allclose(dg,grad,atol=1e-12)
    # Repeated negatives must produce one aggregated output gradient for that context.
    pairs,mult=pack(a[:1],b[:1],proposal[:1])
    obj=Objective(pairs,mult)
    _,grad=obj.evaluate(x,0,True)
    step=x.copy()
    obj.stochastic(n,1,pairs,mult,np.array([0],np.int32),step,.01)
    np.testing.assert_allclose(step,x-.01*grad/n,atol=1e-14)
    return {"directional_derivative_error":float(empirical_error),
            "all_negative_max_gradient_error":float(expected_error),"all_negative_loss_error":abs(dv-val)}


def geometry():
    m=12
    y=np.repeat([0,1],m)
    x=(2*y-1)[:,None].astype(float)
    high=x.copy()
    high[-1]*=10
    short=x.copy()
    short[-1]*=2
    degree=np.arange(2*m)
    scores=compare(high,short,y,degree,starts(2*m,836,50))["scores"]
    assert scores["11"]["esim"]==1 and scores["01"]["esim"]==1
    assert scores["00"]==scores["10"] and scores["unit0"]==scores["unit1"]
    assert scores["00"]["esim"] < .2
    # Independent sklearn check with precisely the same initialization.
    from sklearn.cluster import KMeans
    rng=np.random.default_rng(34)
    z=rng.normal(size=(100,3))
    nodes=starts(len(z),716,1)
    p=two_means(z,nodes)
    other=KMeans(2,init=z[[nodes[0][0],nodes[1][0]]],n_init=1,tol=0,
                 algorithm="lloyd").fit_predict(z)
    assert np.array_equal(p,other) or np.array_equal(p,1-other)
    return {"m":m,"threshold":float(1+2*m/np.sqrt(2*m-1)), "scores":{k:v["esim"] for k,v in scores.items()}}


def integration():
    checks=[]
    for cell in [CELLS[0],CELLS[-1]]:
        adj,_,_,_=graph(cell,907)
        n=adj.shape[0]
        w=walks(adj,cell.rng(907,1),4,20)
        t,m,_=tape(w,n,10,cell.rng(907,20))
        obj=Objective(t,m)
        x=initialize(n,cell.rng(907,2))
        for eta in [0,RATE]:
            a=obj.flows(x,eta)[32]
            b=obj.flows(x,eta,rtol=2e-8,atol=1e-10)[32]
            rel=np.linalg.norm(a-b)/np.linalg.norm(b)
            assert rel<3e-5
            early=obj.flows(x,eta,times=(2,))[2]
            midpoint=obj.midpoint(x,eta,.01,times=(2,))[2]
            independent=np.linalg.norm(early-midpoint)/np.linalg.norm(early)
            assert independent<.001
            checks.append({"cell":cell.name,"eta":eta,"t32_relative_difference":rel,
                           "t2_midpoint_relative_difference":independent})
    return checks


if __name__=="__main__":
    with threadpool_limits(limits=1):
        result={"objective":numerical(),"toy":geometry(),"integration":integration()}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
