"""Graph-paired effects and percentile intervals, with both primary sizes equally weighted."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data import CELLS
from run import OUT


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def effects(result):
    scores=result["scores"]
    s={key:row["esim"] for key,row in scores.items()}
    fwd=s["01"]-s["00"]
    rev=s["11"]-s["10"]
    direction=((s["10"]-s["00"])+(s["11"]-s["01"]))/2
    radial=(fwd+rev)/2
    total=s["11"]-s["00"]
    assert abs(radial+direction-total)<1e-13
    out={"plain":s["00"],"treated":s["11"],"forward_score":s["01"],"reverse_score":s["10"],
         "total":total,"radial":radial,"direction":direction,"forward":fwd,"reverse":rev,
         "interaction":rev-fwd,"unit":s["unit1"]-s["unit0"],
         "plain_unit":s["unit0"], "treated_unit":s["unit1"],
         "hub_only":(s["hub01"]-s["00"]+s["11"]-s["hub10"])/2,
         "accuracy_gain":scores["11"]["accuracy"]-scores["00"]["accuracy"],
         "hub_accuracy_gain":scores["11"]["accuracy_hubs"]-scores["00"]["accuracy_hubs"],
         "other_accuracy_gain":scores["11"]["accuracy_others"]-scores["00"]["accuracy_others"],
         **result["radii"]}
    return out


def boot_weights(cell_num):
    indices=np.random.default_rng([3619,cell_num]).integers(20,size=(9999,20))
    return np.eye(20)[indices].mean(axis=1)


def intervals(data, draws, names):
    ci=np.quantile(draws,[.025,.975],axis=0)
    return {name:[float(data[i]),float(ci[0,i]),float(ci[1,i])] for i,name in enumerate(names)}


def collect(require_all=True):
    datasets=defaultdict(dict)
    reference_file = OUT/"sparse_references.json"
    extended = {}
    if require_all or reference_file.exists():
        extended = {(r["cell"], r["seed"]): r for r in json.loads(reference_file.read_text())}
    for cell_idx,cell in enumerate(CELLS):
        for seed in range(20):
            fname=f"{cell.name}_s{seed:02d}.json.gz"
            stages=["full","native"]
            if cell_idx<2:
                stages+=["expected","dose"]
            if cell_idx==0:
                stages+=["bridge","matrix"]
            rows={}
            for stage in stages:
                path=OUT/stage/fname
                if path.exists():
                    rows[stage]=read(path)
                elif require_all:
                    raise FileNotFoundError(path)
            assert len({r["graph_hash"] for r in rows.values()})<=1
            def add(key,metrics):
                datasets["/".join(map(str,key))][cell_idx,seed]=metrics
            if (cell.name, seed) in extended:
                r = extended[cell.name, seed]
                add(["sparse_reference"], {"bp":r["bp"], "nonbacktracking":r["nonbacktracking"],
                                          "bp_converged":float(r["bp_change"] < 1e-7)})
            if "full" in rows:
                full=rows["full"]
                refs=full["references"]
                add(["reference"],{"bp":refs["bp"]["esim"],"bh":refs["bethe_hessian"]["esim"],
                                  "bp_converged":float(refs["bp_final_change"]<1e-7),
                                  "lcc":full["n_lcc"],"ppmi1":full["windows"]["1"]["matrix"]["esim"],
                                  "ppmi10":full["windows"]["10"]["matrix"]["esim"]})
                for w,win in full["windows"].items():
                    for t,snap in win["times"].items():
                        for arm in ("penalty","sgd"):
                            for geom,val in snap[arm].items():
                                add([arm,w,t,geom],effects(val))
            if "expected" in rows:
                exp=rows["expected"]
                assert full["windows"]["10"]["tape_hash"]==exp["tape_hash"]
                assert full["initial_hash"]==exp["initial_hash"]
                for t,snap in exp["times"].items():
                    for geom,val in snap.items():
                        add(["expected",10,t,geom],effects(val))
            if "native" in rows:
                native=rows["native"]
                for geom,val in (native["geometry"] | ({"native50":native["native50"]} if "native50" in native else {})).items():
                    add(["gensim",10,"end",geom],effects(val))
            if "dose" in rows:
                for name in ("full","native"):
                    vals=rows["dose"][name]
                    ref=vals["hubs"]["1"]["esim"]
                    if name in rows:
                        expected=(full["windows"]["10"]["times"]["32"]["penalty"]["native"]["scores"]["00"]
                                  if name=="full" else native["geometry"]["native"]["scores"]["11"])
                        assert abs(ref-expected["esim"])<1e-10
                    for which,series in vals.items():
                        add(["dose",name,which],{k:v["esim"]-ref for k,v in series.items()})
                    add(["dose",name,"hubs_minus_random"],
                        {k:row["esim"]-vals["random"][k]["esim"] for k,row in vals["hubs"].items()})
            if "bridge" in rows:
                bridge=rows["bridge"]
                if "native" in rows:
                    assert bridge["walk_hash"]==native["walk_hash"]
                    assert bridge["gensim"]["native"]["scores"]["11"]==native["geometry"]["native"]["scores"]["11"]
                for arm in ("penalty","gensim"):
                    for geom,val in bridge[arm].items():
                        add(["bridge_"+arm,10,"end",geom],effects(val))
                add(["bridge_info"],{"pairs_per_node":bridge["positives_per_node"],"time":bridge["t"],
                                     "shrink_spearman":bridge["node_log_shift_spearman"]})
            if "matrix" in rows:
                matrix = rows["matrix"]
                if "bridge" in rows:
                    for key in ("positive_hash", "noise_hash", "native_hash", "walk_hash"):
                        assert matrix[key] == bridge[key]
                    assert matrix["geometry"]["native"]["scores"]["11"] == bridge["gensim"]["native"]["scores"]["11"]
                for geom, val in matrix["geometry"].items():
                    add(["matrix_gensim", 10, "end", geom], effects(val))
                for geom, val in matrix["linearized"].items():
                    add(["linearized_gensim", 10, "end", geom], effects(val))
                add(["matrix_diagnostics"], matrix["descriptive"])
    return datasets


def summarize(datasets):
    result={}
    weights=[boot_weights(i) for i in range(len(CELLS))]
    for name,values in datasets.items():
        res={}
        first=[]
        names=list(next(iter(values.values())))
        for i,cell in enumerate(CELLS):
            subset=[values[i,s] for s in range(20) if (i,s) in values]
            if len(subset)!=20:
                continue
            a=np.array([[row[k] for k in names] for row in subset])
            point=a.mean(axis=0)
            draws=weights[i]@a
            res[cell.name]=intervals(point,draws,names)
            if i<2:
                first.append((point,draws))
        if len(first)==2:
            point=(first[0][0]+first[1][0])/2
            draws=(first[0][1]+first[1][1])/2
            res["primary"]=intervals(point,draws,names)
        result[name]=res
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial",action="store_true",help="Print completed cells without writing results")
    args=ap.parse_args()
    dataset=collect(not args.partial)
    result=summarize(dataset)
    if not args.partial:
        (OUT/"summary.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
        fields=["arm","window","time","geometry","cell","seed","plain","forward_score","reverse_score",
                "treated","total","radial","direction","forward","reverse","interaction","plain_unit",
                "treated_unit","unit","hub_only","high_log","middle_log","relative_log","hub_accuracy_gain"]
        with (OUT/"graph_effects.tsv").open("w") as fh:
            w=csv.DictWriter(fh,fieldnames=fields,delimiter="\t",extrasaction="ignore")
            w.writeheader()
            for arm,rows in dataset.items():
                if len(arm.split("/"))!=4:
                    continue
                tags=dict(zip(fields[:4],arm.split("/")))
                for (idx,seed),val in rows.items():
                    w.writerow({**tags,"cell":CELLS[idx].name,"seed":seed,**val})
    for key in ("penalty/10/32/native","expected/10/32/native","sgd/10/32/native",
                "gensim/10/end/native","bridge_penalty/10/end/native","bridge_gensim/10/end/native",
                "matrix_gensim/10/end/native"):
        cells=result.get(key,{})
        row=cells.get("primary",cells.get(CELLS[0].name))
        if row:
            print(key,{m:[round(v,4) for v in row[m]] for m in ("plain","treated","total","radial","direction","unit","relative_log")})


if __name__=="__main__":
    main()
