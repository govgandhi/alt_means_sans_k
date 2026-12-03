"""Trace native Gensim's actual positives, then fit rank-64 full gradients to them."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from data import CELLS, digest, graph, walks
from expectation import ExpectedObjective
from readout import compare, representations, starts
from run import OUT, get_meta
from gensim_training import set_negative_table, train_checked


class TracedGensim(Word2Vec):
    def prepare_trace(self):
        n=len(self.wv)
        ix=np.argsort(self.wv.index_to_key)
        self.thresholds=np.ascontiguousarray(self.wv.expandos["sample_int"][ix],np.uint32)
        self.positive=np.zeros((n,n))
        self.jobs=[]
        self.trace=ct.CDLL(os.environ["RADIUS_TRACE_LIB"])
        arr=np.ctypeslib.ndpointer
        integers=arr(np.int32,flags="C")
        mask=arr(np.uint8,flags="C")
        self.trace.retain_tokens.argtypes=[ct.c_int,integers,arr(np.uint32,flags="C"),ct.c_uint64,mask]
        self.trace.trace_pairs.argtypes=[ct.c_int,ct.c_int,ct.c_int,integers,mask,integers,
                                         arr(np.float64,flags="C")]

    def _do_train_job(self,sentences,alpha,inits):
        # Reproduce preprocessing with a private clone. Native training consumes its own RNG.
        rng=np.random.RandomState()
        rng.set_state(self.random.get_state())
        state=2**24*int(rng.randint(2**24))+int(rng.randint(2**24))
        words=np.ascontiguousarray(sentences,np.int32)
        assert words.size<=10000 and len(words.shape)==2
        mask=np.empty(words.shape,np.uint8)
        kept=self.trace.retain_tokens(words.size,words,self.thresholds,state,mask)
        radii=np.ascontiguousarray(self.window-rng.randint(self.window,size=kept),np.int32)
        pairs=self.trace.trace_pairs(len(self.wv),*words.shape,words,mask,radii,self.positive)
        result=super()._do_train_job(sentences,alpha,inits)
        native_state=self.random.get_state()
        private=rng.get_state()
        assert result[0]==kept and native_state[2:]==private[2:]
        np.testing.assert_array_equal(native_state[1],private[1])
        self.jobs.append((pairs,float(np.float32(alpha))))
        return result


def noise_law(cumulative, ix):
    # The native kernel applies an unsigned 32-bit draw modulo the table domain
    # and uses an inclusive left binary search. Account for both endpoints.
    table=cumulative.astype(np.int64)
    domain=int(table[-1])
    base,extra=divmod(2**32,domain)
    upto=np.minimum(table,domain-1)+1
    cumulative_mass=(base*upto+np.minimum(upto,extra))/2**32
    return np.diff(np.r_[0.,cumulative_mass])[ix]


def trajectory(obj,x0,jobs,penalized,rtol=2e-6,atol=1e-8):
    n=x0.shape[1]
    rates=np.array([j[1] for j in jobs])
    ends=np.cumsum([j[0]*j[1]/n for j in jobs])
    def velocity(t,flat):
        j=min(np.searchsorted(ends,t,side="right"),len(rates)-1)
        return -obj.evaluate(flat.reshape(x0.shape),rates[j] if penalized else 0)[1].ravel()
    sol=solve_ivp(velocity,(0,ends[-1]),x0.ravel(),method="DOP853",rtol=rtol,atol=atol,t_eval=[ends[-1]])
    if not sol.success or not np.isfinite(sol.y).all():
        raise ArithmeticError(sol.message)
    return sol.y[:,-1].copy().reshape(x0.shape), sol.nfev


def fit(seed,out,meta):
    cell=CELLS[0]
    dest=out/"bridge"/f"{cell.name}_s{seed:02d}.json.gz"
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        if json.loads(gzip.decompress(dest.read_bytes()))["meta"]!=meta:
            raise ValueError(f"Bridge changed since saving {dest}")
        return
    with threadpool_limits(limits=1):
        adj,y,_,ids=graph(cell,seed)
        n=len(y)
        corpus=walks(adj,cell.rng(seed,81),10,80)
        sentences=corpus.tolist()
        g=TracedGensim(vector_size=64,negative=5,sg=1,min_count=0,window=10,sample=.001,
                       ns_exponent=.75,workers=1,epochs=1,alpha=.025,min_alpha=.0001,seed=7000+seed)
        g.build_vocab(sentences)
        set_negative_table(g)
        g.prepare_trace()
        ix=np.argsort(g.wv.index_to_key)
        initial=np.array([g.wv.vectors[ix],g.syn1neg[ix]],dtype=float)
        q=noise_law(g.cum_table,ix)
        train_checked(g,sentences)
        native=np.array([g.wv.vectors[ix],g.syn1neg[ix]],dtype=float)
        assert sum(j[0] for j in g.jobs)==g.positive.sum()
        obj=ExpectedObjective(g.positive,q,library=os.environ["RADIUS_EXPECTED64_LIB"])
        plain,fev0=trajectory(obj,initial,g.jobs,False)
        pen,fev1=trajectory(obj,initial,g.jobs,True)
        degree=np.diff(adj.indptr)
        anchor=starts(n,seed+650)
        baseline=representations(plain)
        result={"cell":vars(cell),"seed":seed,"graph_hash":digest(adj.indptr,adj.indices,ids,y),
                "walk_hash":digest(corpus),"positive_hash":digest(g.positive),"noise_hash":digest(q),
                "initial_hash":digest(initial),"native_hash":digest(native),"jobs":g.jobs,"meta":meta,
                "t":sum(m*alpha/n for m,alpha in g.jobs),"positives_per_node":g.positive.sum()/n,
                "function_evaluations":[fev0,fev1]}
        for name,vector in (("penalty",pen),("gensim",native)):
            final=representations(vector)
            result[name]={}
            for rep in final:
                for centered in (False,True):
                    result[name][rep+("_centered" if centered else "")]=compare(
                        baseline[rep],final[rep],y,degree,anchor,centered)
            result[name]["native50"]=compare(baseline["native"],final["native"],y,degree,starts(n,seed+650,50))
        r0,rp,rg=(np.linalg.norm(z[0],axis=1) for z in (plain,pen,native))
        result["node_log_shift_spearman"]=spearmanr(np.log(rp/r0),np.log(rg/r0)).statistic
        if seed==0:
            np.savez_compressed(dest.parent/f"{cell.name}_example.npz",labels=y,degree=degree,
                                initial=initial,plain=plain,penalty=pen,native=native,q=q,
                                positive=g.positive.astype(np.int32),jobs=g.jobs)
        tmp=dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
        tmp.replace(dest)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--seeds",type=int,default=20)
    ap.add_argument("--out",type=Path,default=OUT)
    args=ap.parse_args()
    meta=get_meta("native")
    for path in (Path(__file__),Path(__file__).with_name("trace.cpp"),Path(__file__).with_name("expected.cpp"),
                 Path(__file__).with_name("expectation.py"),OUT.parents[1]/"analysis/community_radius_bridge.md"):
        meta["code"][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        tasks=[pool.submit(fit,s,args.out,meta) for s in range(args.seeds)]
        for k,f in enumerate(as_completed(tasks),1):
            f.result()
            print(f"native-corpus full gradient {k}/{len(tasks)}, {time.monotonic()-start:.1f}s",flush=True)
