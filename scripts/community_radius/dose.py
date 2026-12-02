"""Intervene directly on the lengths of hubs in the primary fits."""

import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from gensim.models import Word2Vec
from threadpoolctl import threadpool_limits

from data import CELLS, digest, graph, tape, walks
from fit import Objective, initialize
from readout import degree_groups, metric, starts, two_means
from run import OUT
from gensim_training import set_negative_table, train_checked


def run_job(args):
    cell,seed=args
    with threadpool_limits(limits=1):
        adj,y,_,ids = graph(cell,seed)
        n = len(y)
        anchor=starts(n,seed+650)
        degree=np.diff(adj.indptr)
        high,_=degree_groups(degree)
        placebo=np.zeros(n,dtype=bool)
        placebo[cell.rng(seed,701).choice(n,high.sum(),replace=False)] = True
        w=walks(adj,cell.rng(seed,1),4,20)
        pairs,weight,_=tape(w,n,10,cell.rng(seed,20))
        obj=Objective(pairs,weight)
        plain=obj.flows(initialize(n,cell.rng(seed,2)),0)[32][0]
        corpus=walks(adj,cell.rng(seed,81),10,80).tolist()
        model=Word2Vec(vector_size=64,window=10,negative=5,min_count=0,sg=1,workers=1,
                       sample=.001,ns_exponent=.75,epochs=1,seed=7000+seed,alpha=.025,min_alpha=.0001)
        model.build_vocab(corpus)
        set_negative_table(model)
        train_checked(model,corpus)
        native=model.wv.vectors[np.argsort(model.wv.index_to_key)].astype(float)
        result={"cell":vars(cell),"seed":seed,"graph_hash":digest(adj.indptr,adj.indices,ids,y)}
        for name,x in (("full",plain),("native",native)):
            vals={}
            for group,mask in (("hubs",high),("random",placebo)):
                vals[group]={}
                for factor in (.5,.75,1,1.5,2):
                    changed=x.copy()
                    changed[mask]*=factor
                    vals[group][str(factor)] = metric(y,two_means(changed,anchor),high)
            result[name]=vals
        parent=OUT/"dose"
        parent.mkdir(exist_ok=True,parents=True)
        dest=parent/f"{cell.name}_s{seed:02d}.json.gz"
        tmp=dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
        tmp.replace(dest)
    return 1


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        jobs=[(c,s) for s in range(20) for c in CELLS[:2]]
        for k,_ in enumerate(pool.map(run_job,jobs),1):
            if k%10==0:
                print(f"dose {k}/{len(jobs)}",flush=True)
