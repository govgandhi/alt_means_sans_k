"""Audit existing norm-turnover results without retraining embeddings.

Inputs: repository Python source, committed JSON/JSONL results and NetScience GML.
Outputs: empirical_checks.json beside this script; no production data are changed.
Run from a clean checkout: python3 'research_notes/Norm turnover correctness and potential/empirical_checks.py'
Audit runtime: Python 3.12.12, numpy==2.4.1, scipy==1.17.1, networkx==3.6.1,
scikit-learn==1.8.0, matplotlib==3.10.8. Actual versions are recorded in output.
Regenerated walks use original documented seeds. These checks do not establish
which dependency versions generated historical results. Post-hoc baselines are
explicitly diagnostic and do not create new prospective evidence.
"""
from __future__ import annotations
import ast
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any
import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_suffix('.json')
sys.path.insert(0, str(ROOT / 'scripts'))
import simulate_turnover_surface as controlled
import simulate_exact_center_exposure as exact


def load_function(path: Path, name: str) -> Any:
    """Load one original function through AST without optional Gensim import."""
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {'np': np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def corr(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)


def bin_data(rows: list[dict[str, Any]], bins: int = 6) -> tuple[np.ndarray, np.ndarray]:
    logdegree = np.log([row['degree'] for row in rows])
    edges = np.unique(np.quantile(logdegree, np.linspace(0, 1, bins + 1)))
    labels = np.clip(np.digitize(logdegree, edges[1:-1], right=True), 0, len(edges) - 2)
    return labels, np.array([np.exp(logdegree[labels == i].mean()) for i in np.unique(labels)])


def compare(rows: list[dict[str, Any]]) -> dict[str, Any]:
    y = np.array([r['raw_norm'] for r in rows])
    p = np.array([r['predicted_raw_norm'] for r in rows])
    labels, degrees = bin_data(rows)
    ybins = np.array([y[labels == i].mean() for i in np.unique(labels)])
    pbins = np.array([p[labels == i].mean() for i in np.unique(labels)])
    reps = np.array([r['replicate'] for r in rows])
    counts, errors, replicate_peaks = [], [], []
    for label in np.unique(labels):
        selected = labels == label
        means = np.array([y[selected & (reps == r)].mean() for r in np.unique(reps)])
        errors.append({'node_se': float(y[selected].std()/np.sqrt(selected.sum())),
                       'replicate_se': float(means.std(ddof=1)/np.sqrt(len(means))),
                       'replicate_means': means.tolist()})
        counts.append(int(selected.sum()))
    for r in np.unique(reps):
        b = np.array([y[(labels == i) & (reps == r)].mean() for i in np.unique(labels)])
        replicate_peaks.append(int(b.argmax()))
    return {'n': len(rows), 'spearman': corr(y,p), 'rmse': float(np.sqrt(np.mean((y-p)**2))),
            'r_squared': float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)),
            'mean_observed': float(y.mean()), 'mean_predicted':float(p.mean()),
            'degree_bins': degrees.tolist(), 'counts': counts,
            'observed_bins': ybins.tolist(), 'predicted_bins': pbins.tolist(),
            'observed_peak':int(ybins.argmax()), 'predicted_peak':int(pbins.argmax()),
            'replicate_peaks_common_bins':replicate_peaks, 'errors':errors}


def main() -> None:
    report: dict[str, Any] = {'runtime': {'python':platform.python_version(),
        **{p:importlib.metadata.version(p) for p in ('numpy','scipy','networkx','scikit-learn','matplotlib')}}}
    result_dir = ROOT/'results/prospective_validation'
    manifest=json.loads((result_dir/'freeze_manifest.json').read_text())
    paths={'protocol_sha256':result_dir/'protocol.json',
           'human_protocol_sha256':ROOT/'analysis/prospective_validation_protocol.md',
           'calibration_sha256':result_dir/'calibration.jsonl',
           'predictions_sha256':result_dir/'frozen_predictions.jsonl'}
    report['hashes']={k:{'actual':hashlib.sha256(p.read_bytes()).hexdigest(),
                         'matches':hashlib.sha256(p.read_bytes()).hexdigest()==manifest[k]} for k,p in paths.items()}
    outcomes=read_jsonl(result_dir/'outcomes.jsonl')
    frozen=read_jsonl(result_dir/'frozen_predictions.jsonl')
    calibration=read_jsonl(result_dir/'calibration.jsonl')
    key=lambda r:(r['family'],r['replicate'],r['threshold'],r['node'])
    frozen_map={key(r):r for r in frozen}
    report['frozen_matches']={'rows':len(outcomes),'unique_outcome_keys':len({key(r) for r in outcomes}),
       'unique_prediction_keys':len(frozen_map), 'same_keys':set(map(key,outcomes))==set(frozen_map),
       'all_fields_match': all(all(r[k]==v for k,v in frozen_map[key(r)].items()) for r in outcomes),
       'outcomes_hash_matches': hashlib.sha256((result_dir/'outcomes.jsonl').read_bytes()).hexdigest()==json.loads((result_dir/'summary.json').read_text())['outcomes_sha256']}
    report['pooled_spearman']=corr(np.array([r['raw_norm'] for r in outcomes]),np.array([r['predicted_raw_norm'] for r in outcomes]))
    groups=sorted({(r['family'],r['threshold']) for r in outcomes})
    report['conditions']={f'{family}:{threshold}':compare([r for r in outcomes if r['family']==family and r['threshold']==threshold]) for family,threshold in groups}
    report['noise_marginal_difference']={}
    for family,threshold in groups:
        measurements=[]
        for rep in sorted({r['replicate'] for r in outcomes if r['family']==family}):
            local=[r for r in outcomes if r['family']==family and r['threshold']==threshold and r['replicate']==rep]
            tokens=np.array([r['retained_tokens'] for r in local]); pairs=np.array([r['realized_positive_pairs'] for r in local])
            measurements.append({'replicate':rep,'total_tokens':int(tokens.sum()),'total_pairs':int(pairs.sum()),
               'tv_pair_vs_token_marginal':float(np.abs(pairs/pairs.sum()-tokens/tokens.sum()).sum()/2)})
        report['noise_marginal_difference'][f'{family}:{threshold}']=measurements
    sample_walks=load_function(ROOT/'scripts/simulate_norm_frequency.py','sample_walks')
    walks,counts=sample_walks([np.array([1]),np.array([0])],np.array([1.,0.]),1,5,np.random.default_rng(0))
    report['minimal_count_example']={'walks':walks,'returned_counts':counts.tolist(),'actual_counts':np.bincount(np.concatenate(walks),minlength=2).tolist()}
    report['regenerated_walk_counts']=[]
    specifications=[('configuration',i,10000+i) for i in range(5)]+[('barabasi_albert',101,20101),('powerlaw_cluster',201,30201),('netscience',301,40301)]
    for family,seed,walkseed in specifications:
        if family=='configuration': graph=exact.configuration_graph(600,3,seed)
        elif family=='barabasi_albert': graph=nx.barabasi_albert_graph(600,3,seed=seed)
        elif family=='powerlaw_cluster': graph=nx.powerlaw_cluster_graph(600,3,0.35,seed=seed)
        else:
            graph=nx.Graph(nx.read_gml(ROOT/'are_angles_important/netscience/netscience.gml'))
            graph=nx.convert_node_labels_to_integers(graph.subgraph(max(nx.connected_components(graph),key=len)).copy(),ordering='sorted')
        _,neighbors,degree=exact.graph_arrays(graph)
        walks,counts=sample_walks(neighbors,degree/degree.sum(),len(degree)*300,5,np.random.default_rng(walkseed))
        truth=np.bincount(np.concatenate(walks),minlength=len(degree))
        record={'family':family,'seed':seed,'nodes':len(degree),'edges':graph.number_of_edges(),
            'returned_sum':int(counts.sum()),'true_sum':int(truth.sum()),'undercount_fraction':float(1-counts.sum()/truth.sum()),
            'node_relative_undercount_min':float((1-counts/truth).min()),'node_relative_undercount_max':float((1-counts/truth).max()),
            'probability_total_variation':float(np.abs(counts/counts.sum()-truth/truth.sum()).sum()/2),
            'thresholds':{}}
        for t in (3e-4,1e-3,3e-3):
            wrong_keep=exact.gensim_keep_probability(counts/counts.sum(),t)
            true_keep=exact.gensim_keep_probability(truth/truth.sum(),t)
            record['thresholds'][str(t)]={'max_abs_keep_error':float(np.max(np.abs(wrong_keep-true_keep))),
                  'reported_expected_retained':float(counts@wrong_keep),'actual_expected_retained':float(truth@true_keep)}
        old_totals=np.array([record['thresholds'][str(t)]['reported_expected_retained'] for t in (3e-4,1e-3,3e-3)])
        new_totals=np.array([record['thresholds'][str(t)]['actual_expected_retained'] for t in (3e-4,1e-3,3e-3)])
        record['old_epochs']=np.rint(5*old_totals[-1]/old_totals).astype(int).tolist()
        record['corrected_epochs']=np.rint(5*new_totals[-1]/new_totals).astype(int).tolist()
        if family!='configuration':
            expected=[r for r in outcomes if r['family']==family and r['replicate']==seed and r['threshold']==3e-4]
            record['matches_frozen_degrees']=np.array_equal(degree,[r['degree'] for r in expected])
        report['regenerated_walk_counts'].append(record)
        print('walk check',family,seed,flush=True)
    report['allocation_checks']=[]
    for seed in range(5):
        graph=exact.configuration_graph(600,3,seed);adj,_,degree=exact.graph_arrays(graph)
        transition=adj/degree[:,None]
        for beta in controlled.CALIBRATION_BETAS:
            previous=None
            for mixing in controlled.CALIBRATION_LAMBDAS:
                condition=controlled.Condition('audit',beta,mixing,None,False)
                centers,contexts,cc,q,intended,empirical,rowerr,margerr=controlled.allocate_pairs(transition,degree/degree.sum(),controlled.Config(),condition)
                intended_q=(cc/cc.sum())@transition
                item={'seed':seed,'beta':beta,'lambda':mixing,'zero_noise_nodes':int((q==0).sum()),
                  'marginal_tv_from_intended':float(np.abs(q-intended_q).sum()/2),'max_marginal_error':margerr,
                  'max_row_error':rowerr,'intended_kl_mean':float(intended.mean()),'empirical_kl_mean':float(empirical.mean()),
                  'max_abs_kl_error':float(np.abs(empirical-intended).max()),
                  'tv_from_lambda_zero':0.0 if previous is None else float(np.abs(q-previous).sum()/2)}
                if previous is None: previous=q.copy()
                report['allocation_checks'].append(item)
        print('allocation check',seed,flush=True)
    # All baseline evaluation here is retrospective; no tuning against outcomes.
    report['diagnostic_baselines']={}
    for features in [('pairs',),('kl',),('degree',),('pairs','kl')]:
        def features_for(rows: list[dict[str, Any]]) -> np.ndarray:
            return np.column_stack([np.log([r['realized_positive_pairs'] for r in rows]) if f=='pairs' else np.log([r['degree'] for r in rows]) if f=='degree' else [r['context_kl'] for r in rows] for f in features])
        model=ExtraTreesRegressor(n_estimators=400,min_samples_leaf=40,max_features=len(features),random_state=20260813,n_jobs=1)
        model.fit(features_for(calibration),[r['raw_norm'] for r in calibration])
        prediction=model.predict(features_for(outcomes))
        local=[dict(r,predicted_raw_norm=float(p)) for r,p in zip(outcomes,prediction)]
        results={f'{f}:{t}':compare([r for r in local if r['family']==f and r['threshold']==t]) for f,t in groups}
        errors=[abs(r['predicted_peak']-r['observed_peak']) for r in results.values()]
        report['diagnostic_baselines']['+'.join(features)]={'pooled_spearman':corr(np.array([r['raw_norm'] for r in local]),prediction),
          'median_peak_error':float(np.median(errors)),'fraction_within_one_bin':float(np.mean(np.array(errors)<=1)),
          'per_condition_spearman':{k:v['spearman'] for k,v in results.items()},
          'per_condition_peak_error':dict(zip(results,errors)),
          'max_abs_difference_from_frozen':float(np.max(np.abs(prediction-np.array([r['predicted_raw_norm'] for r in outcomes]))))}
        print('baseline check',features,flush=True)
    OUT.write_text(json.dumps(report,indent=2)+'\n')
    print(OUT)


if __name__=='__main__': main()
