"""Independent per-job integration and Gensim trace checks for the rank-64 comparison."""

import ctypes as ct
import json
import os

import numpy as np
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from data import CELLS
from expectation import ExpectedObjective
from readout import compare, starts
from run import OUT


def trace_check():
    lib=ct.CDLL(os.environ["RADIUS_TRACE_LIB"])
    arr=np.ctypeslib.ndpointer
    ids=arr(np.int32,flags="C")
    byte=arr(np.uint8,flags="C")
    lib.retain_tokens.argtypes=[ct.c_int,ids,arr(np.uint32,flags="C"),ct.c_uint64,byte]
    lib.trace_pairs.argtypes=[ct.c_int,ct.c_int,ct.c_int,ids,byte,ids,arr(np.float64,flags="C")]
    tokens=np.array([[1,1,2,0,1,2],[0,2,1,0,0,2]],dtype=np.int32)
    cut=np.array([2**32-1,2**32//2,2**32*3//4],np.uint32)
    state=281351
    mask=np.empty(tokens.shape,np.uint8)
    n=lib.retain_tokens(tokens.size,tokens,cut,state,mask)
    expected=np.zeros_like(mask)
    for index,word in np.ndenumerate(tokens):
        expected[index]=state>>16<=cut[word]
        state=(state*25214903917+11)%(2**48)
    np.testing.assert_array_equal(mask,expected)
    radius=np.random.default_rng(14).integers(1,4,n,dtype=np.int32)
    actual=np.zeros((3,3))
    numbers=lib.trace_pairs(3,*tokens.shape,tokens,mask,radius,actual)
    ref=np.zeros_like(actual)
    k=0
    for words,keep in zip(tokens,expected):
        sent=words[keep.astype(bool)]
        for i,target in enumerate(sent):
            for j,source in enumerate(sent):
                if 0<abs(i-j)<=radius[k]:
                    ref[source,target]+=1
            k+=1
    np.testing.assert_array_equal(actual,ref)
    assert numbers==ref.sum()
    return int(numbers)


def integration():
    z=np.load(OUT/"bridge"/f"{CELLS[0].name}_example.npz")
    obj=ExpectedObjective(z["positive"],z["q"],library=os.environ["RADIUS_EXPECTED64_LIB"])
    x=z["initial"].copy()
    n=x.shape[1]
    for count,rate in z["jobs"]:
        end=count*rate/n
        # Integrate each discontinuity in the native schedule exactly at its boundary.
        def velocity(t,flat):
            return -obj.evaluate(flat.reshape(x.shape),rate)[1].ravel()
        sol=solve_ivp(velocity,(0,end),x.ravel(),method="DOP853",rtol=2e-8,
                      atol=1e-10,t_eval=[end])
        assert sol.success
        x=sol.y[:,-1].copy().reshape(x.shape)
    relative=float(np.linalg.norm(x-z["penalty"])/np.linalg.norm(x))
    radii=np.linalg.norm(x[0],axis=1)/np.linalg.norm(z["penalty"][0],axis=1)
    scores=compare(z["penalty"][0],x[0],z["labels"],z["degree"],starts(n,650))["scores"]
    assert relative<1e-4 and max(abs(radii-1))<1e-4
    return {"relative_factor_error":relative,"max_relative_radius_error":float(max(abs(radii-1))),
            "esim_difference":scores["11"]["esim"]-scores["00"]["esim"]}


if __name__=="__main__":
    with threadpool_limits(limits=1):
        checks={"trace_pairs":trace_check(),"independent_integration":integration()}
    (OUT/"bridge_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(checks)
