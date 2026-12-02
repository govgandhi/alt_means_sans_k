"""Replay unchanged historical custom-SGNS studies and verify their summaries.

Run `python3 replay_current_parcels.py --source COMBINED_CHECKOUT --run` in the
pinned PR35 runtime to regenerate 20 exact-center and 95 turnover-grid fits,
plus the existing post-hoc baseline fits, in this notes directory. Without
--run, audit already regenerated files. No original result is overwritten.
Writes replay_manifest.json and graph-level summaries of recovered node CSVs.
All seeds/configuration come unchanged from the original scripts. Numerical
summary deviations are recorded individually, with tolerance 1e-10.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def differences(new: object, old: object, path: str = '') -> list[dict]:
    if isinstance(new, dict) and isinstance(old, dict):
        assert new.keys() == old.keys(), path
        return [r for key in new for r in differences(new[key], old[key], path+'/'+key)]
    if isinstance(new, list) and isinstance(old, list):
        assert len(new) == len(old), path
        return [r for i,(a,b) in enumerate(zip(new,old)) for r in differences(a,b,path+'/'+str(i))]
    if new == old:
        return []
    assert isinstance(new,(float,int)) and isinstance(old,(float,int)), path
    delta = abs(new-old)
    assert delta < 1e-10, (path,new,old)
    return [{'path':path,'new':new,'original':old,'absolute_difference':delta}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    root=args.source.resolve(); dest=Path(__file__).parent
    cases=[('exact_center_exposure','simulate_exact_center_exposure.py','exact_center_reproduction','--output-dir'),
           ('turnover_surface','simulate_turnover_surface.py','turnover_reproduction','--output-dir'),
           ('prospective_baselines','prospective_baselines.py','baseline_reproduction','--output')]
    environment=os.environ.copy()
    environment.update({'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLCONFIGDIR':str(dest/'matplotlib_cache')})
    result={'runtime':sys.version,'packages':{x:importlib.metadata.version(x) for x in ['numpy','scipy','networkx','gensim','scikit-learn','matplotlib']},'cases':[]}
    for family,script,folder,flag in cases:
        command=[sys.executable,str(root/'scripts'/script),flag,str(dest/folder)]
        if args.run:
            with (dest/(folder+'.log')).open('w') as log:
                subprocess.run(command,cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
        new_path=dest/folder/'summary.json'; old_path=root/'results'/family/'summary.json'
        deltas=differences(json.loads(new_path.read_text()),json.loads(old_path.read_text()))
        case={'family':family,'command':command,'summary_bit_identical':not deltas,
              'max_summary_difference':max((r['absolute_difference'] for r in deltas),default=0),
              'differences':deltas,'original_summary_sha256':sha(old_path),
              'source_sha256':{str(p.relative_to(root)):sha(p) for p in sorted((root/'scripts').rglob('*.py'))},
              'output_sha256':{p.name:sha(p) for p in sorted((dest/folder).iterdir()) if p.is_file()}}
        node_path=dest/folder/'node_results.csv'
        if node_path.exists():
            rows=list(csv.DictReader(node_path.open()))
            case['node_rows']=len(rows)
            unique_nodes={(int(r['seed']),int(r['node'])):float(r['degree']) for r in rows}
            edges=np.unique(np.quantile(np.log(list(unique_nodes.values())),np.linspace(0,1,9)))
            per_graph=[]
            for condition in sorted({r['condition'] for r in rows}):
                for seed in range(5):
                    chosen=[r for r in rows if r['condition']==condition and int(r['seed'])==seed]
                    labels=np.digitize(np.log([float(r['degree']) for r in chosen]),edges[1:-1],right=True)
                    for response in ['raw_norm','balanced_norm']:
                        norms=np.array([float(r[response]) for r in chosen])
                        means=np.array([norms[labels==k].mean() for k in np.unique(labels)])
                        per_graph.append({'condition':condition,'seed':seed,'response':response,'means':means.tolist(),
                                          'upper_gap':float(means[-1]-means[-2]),'high_low':float(means[-1]-means[0]),
                                          'interior_peak':bool(0<means.argmax()<len(means)-1)})
            (dest/folder/'graph_curves.json').write_text(json.dumps(per_graph,indent=2)+'\n')
            case['output_sha256']['graph_curves.json']=sha(dest/folder/'graph_curves.json')
        result['cases'].append(case)
    (dest/'replay_manifest.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print([(r['family'],r.get('node_rows'),r['max_summary_difference']) for r in result['cases']])


if __name__=='__main__':
    main()
