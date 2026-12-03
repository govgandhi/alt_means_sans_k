"""Run or resume paired community-recovery tests. See analysis/community_radius_protocol.md."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from baselines import graph_baselines, matrix_baseline
from data import CELLS, digest, graph, tape, walks
from fit import RATE, TIMES, Objective, initialize
from readout import compare, representations, starts

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/community_radius"


def get_meta(stage):
    src = Path(__file__).resolve().parent
    files = ["run.py","data.py","readout.py","fit.py","baselines.py",
             "native.py" if stage=="native" else "sgns.cpp"]
    paths = [src/f for f in files] + [ROOT/"analysis/community_radius_protocol.md"]
    return {"code":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "packages":{p:version(p) for p in ("numpy","scipy","scikit-learn","gensim")},
            "python":platform.python_version()}


def full_experiments(adj,y,theta,cell,seed,anchors,example):
    degree = np.diff(adj.indptr)
    n = len(y)
    sampled = walks(adj,cell.rng(seed,1),4,20)
    common = initialize(n,cell.rng(seed,2))
    result = {"walk_hash":digest(sampled),"initial_hash":digest(common),
              "references":graph_baselines(adj,y,theta,cell,anchors),"windows":{}}
    for window in (1,10):
        pairs, weights, q = tape(sampled,n,window,cell.rng(seed,10+window))
        obj = Objective(pairs,weights)
        flows, steps = {}, {}
        for name,eta in (("plain",0),("penalty",RATE)):
            flows[name] = obj.flows(common,eta)
            steps[name] = obj.nfev
        flows["sgd"] = obj.sgd(common,cell.rng(seed,40+window))
        rec = {"pairs":len(pairs),"tape_hash":digest(pairs,weights,q),"function_evaluations":steps,
               "matrix":matrix_baseline(pairs,q,y,degree,anchors),"times":{}}
        for t in TIMES:
            geom = {name:representations(snap[t]) for name,snap in flows.items()}
            snap = {"loss":{name:obj.evaluate(fits[t],0,True)[0] for name,fits in flows.items()}}
            for name in ("penalty","sgd"):
                measure = {}
                for key in ("native","balanced"):
                    for center in (False,True):
                        measure[key+("_centered" if center else "")] = compare(
                            geom["plain"][key],geom[name][key],y,degree,anchors,center)
                if t==32 and window==10 and cell.degree==5 and cell.signal==1.25 and not cell.hubs:
                    measure["native50"] = compare(geom["plain"]["native"],geom[name]["native"],
                                                  y,degree,starts(n,seed+650,50))
                snap[name] = measure
            rec["times"][str(t)] = snap
        result["windows"][str(window)] = rec
        if example is not None:
            for name, fits in flows.items():
                example[f"w{window}_{name}"] = fits[32]
            example[f"w{window}_pairs"],example[f"w{window}_mult"] = pairs,weights
            example[f"w{window}_q"] = q
    return result


def job(cell,seed,stage,meta,out):
    directory = out/stage
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/f"{cell.name}_s{seed:02d}.json.gz"
    if path.exists():
        if json.loads(gzip.decompress(path.read_bytes()))["meta"] != meta:
            raise ValueError(f"Changed code or settings for {path}")
        return
    with threadpool_limits(limits=1):
        a,y,theta,ids = graph(cell,seed)
        example = {} if seed==0 and cell.degree==5 and cell.signal==1.25 and not cell.hubs else None
        anchors = starts(len(y),seed+650)
        if stage == "native":
            from native import benchmark
            result, models = benchmark(a,y,cell,seed,anchors)
            if example is not None:
                example["small"],example["large"] = models
        else:
            result = full_experiments(a,y,theta,cell,seed,anchors,example)
        if example is not None:
            np.savez_compressed(directory/f"{cell.name}_example.npz",ids=ids,labels=y,
                                degree=np.diff(a.indptr),indptr=a.indptr,indices=a.indices,**example)
        result.update(cell=vars(cell),seed=seed,n_lcc=len(y),graph_hash=digest(a.indptr,a.indices,ids,y),
                      stage=stage,meta=meta)
        encoded = json.dumps(result,allow_nan=False,separators=(",",":")).encode()
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(gzip.compress(encoded,mtime=0))
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("full","native"))
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--seeds",type=int,default=20)
    parser.add_argument("--cells",type=int,nargs="*",default=range(len(CELLS)))
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    meta = get_meta(args.stage)
    jobs = [(CELLS[c],s) for s in range(args.seeds) for c in args.cells]
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        pending = [pool.submit(job,c,s,args.stage,meta,args.out) for c,s in jobs]
        for done,future in enumerate(as_completed(pending),1):
            future.result()
            if done==1 or done%10==0 or done==len(jobs):
                print(f"{args.stage} {done}/{len(jobs)}, {time.monotonic()-start:.1f}s",flush=True)


if __name__ == "__main__":
    main()
