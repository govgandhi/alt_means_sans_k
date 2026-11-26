"""Follow the full SGNS gradient after exact integration over the five negatives."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
import os
import time
import weakref
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import CELLS, digest, graph, tape, walks
from fit import RATE, TIMES, Objective, initialize
from readout import compare, representations, starts
from run import OUT, get_meta


class ExpectedObjective(Objective):
    def __init__(self, positive, q, library=None):
        self.positive = np.ascontiguousarray(positive,dtype=float)
        self.count = self.positive.sum(axis=1)
        self.q = np.ascontiguousarray(q,dtype=float)
        self.total = self.count.sum()
        assert np.isclose(q.sum(),1)
        n = len(q)
        lib = ct.CDLL(library or os.environ["RADIUS_EXPECTED_LIB"])
        self.rank = lib.expected_rank()
        array = np.ctypeslib.ndpointer(np.float64,flags="C")
        lib.expected_workspace.argtypes = [ct.c_int]
        lib.expected_workspace.restype = ct.c_void_p
        lib.expected_free.argtypes = [ct.c_void_p]
        lib.expected_free.restype = None
        self.workspace = lib.expected_workspace(n)
        self._free = weakref.finalize(self,lib.expected_free,self.workspace)
        self.grad = lib.expected_gradient
        self.grad.argtypes = [ct.c_void_p,ct.c_int,array,array,array,array,array,ct.c_double,ct.c_int]
        self.grad.restype = ct.c_double

    def evaluate(self, x, eta, measure=False):
        n = len(self.q)
        if x.shape != (2,n,self.rank):
            raise ValueError("Factor dimension differs from the compiled expected-negative kernel")
        g = np.empty_like(x)
        value = self.grad(self.workspace,n,self.positive,self.count,self.q,x,g,eta,int(measure))
        return value/self.total, g*(n/self.total)


def work(cell,seed,out,meta):
    dest = out/"expected"/f"{cell.name}_s{seed:02d}.json.gz"
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        if json.loads(gzip.decompress(dest.read_bytes()))["meta"] != meta:
            raise ValueError(f"Changed expected-negative settings for {dest}")
        return
    with threadpool_limits(limits=1):
        a,y,_,ids = graph(cell,seed)
        n = len(y)
        w = walks(a,cell.rng(seed,1),4,20)
        pairs,mult,q = tape(w,n,10,cell.rng(seed,20))
        counts = np.bincount(pairs[:,0]*n+pairs[:,1],minlength=n*n).reshape(n,n)
        obj = ExpectedObjective(counts,q)
        initial = initialize(n,cell.rng(seed,2))
        plain = obj.flows(initial,0)
        nfev0 = obj.nfev
        pen = obj.flows(initial,RATE)
        result = {"cell":vars(cell),"seed":seed,"graph_hash":digest(a.indptr,a.indices,ids,y),
                  "tape_hash":digest(pairs,mult,q),"initial_hash":digest(initial),"meta":meta,
                  "function_evaluations":[nfev0,obj.nfev],"times":{}}
        for t in TIMES:
            aa,bb = representations(plain[t]),representations(pen[t])
            measures = {}
            for geom in aa:
                for center in (False,True):
                    measures[geom+("_centered" if center else "")] = compare(
                        aa[geom],bb[geom],y,np.diff(a.indptr),starts(n,650+seed),center)
            result["times"][str(t)] = measures
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
        tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--seeds",type=int,default=20)
    ap.add_argument("--cells",type=int,nargs="+",default=[0,1])
    ap.add_argument("--out",type=Path,default=OUT)
    args = ap.parse_args()
    meta = get_meta("full")
    for path in (Path(__file__),Path(__file__).with_name("expected.cpp"),
                 OUT.parents[1]/"analysis/community_radius_noise_check.md"):
        meta["code"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as executor:
        jobs = [executor.submit(work,CELLS[i],s,args.out,meta) for s in range(args.seeds) for i in args.cells]
        for i,f in enumerate(as_completed(jobs),1):
            f.result()
            if i==1 or i%4==0:
                print(f"expected {i}/{len(jobs)}, {time.monotonic()-start:.1f}s",flush=True)


if __name__ == "__main__":
    main()
