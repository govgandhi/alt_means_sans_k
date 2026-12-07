"""Record audit provenance and verify regenerated feature records, without training.

Inputs: empirical_checks.json, frozen target rows, source scripts and result summaries.
Output: empirical_provenance.json. Run after empirical_checks.py using python3.
Dependencies/versions and original seeds are recorded by empirical_checks.json.
Only three target corpora are regenerated (first seed of each family), and no
embedding is trained. Regenerated fields are compared exactly to frozen records.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import networkx as nx
from empirical_checks import ROOT, load_function, read_jsonl, exact


def main() -> None:
    directory=Path(__file__).parent
    data=json.loads((directory/'empirical_checks.json').read_text())
    paths=[ROOT/'paper/current/main.tex']+list((ROOT/'scripts').glob('simulate_*.py'))+[ROOT/'scripts/prospective_norm_turnover.py']+list((ROOT/'results/prospective_validation').glob('*.json*'))+list(directory.glob('empirical_*.py'))+[ROOT/'are_angles_important/netscience/netscience.gml']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    original=json.loads((ROOT/'results/turnover_surface/summary.json').read_text())['checks']
    allocation=data['allocation_checks']
    report={'source_and_data_sha256':hashes,'audit_runtime':data['runtime'],
      'allocation_error_comparison':{'original_max_row_error':original['maximum_row_allocation_error'],
        'regenerated_max_row_error':max(r['max_row_error'] for r in allocation),
        'original_max_marginal_error':original['maximum_context_marginal_error'],
        'regenerated_max_marginal_error':max(r['max_marginal_error'] for r in allocation)},
      'gensim_exposure_summary_comparison':{},'target_feature_regeneration':[]}
    sweep=json.loads((ROOT/'results/gensim_threshold_sweep/summary.json').read_text())
    for threshold,name in [(3e-4,'t3e-4'),(1e-3,'t1e-3'),(3e-3,'t3e-3')]:
        rows=[r for r in data['regenerated_walk_counts'] if r['family']=='configuration']
        reported=float(np.mean([r['thresholds'][str(threshold)]['reported_expected_retained'] for r in rows]))*5
        corrected=float(np.mean([r['thresholds'][str(threshold)]['actual_expected_retained'] for r in rows]))*5
        original_total=sweep['conditions']['fixed_epochs'][name]['mean_expected_total_retained_centers']
        report['gensim_exposure_summary_comparison'][str(threshold)]={'original_total':original_total,'recomputed_buggy_total':reported,'corrected_total':corrected}
    sample=load_function(ROOT/'scripts/simulate_norm_frequency.py','sample_walks')
    thin=load_function(ROOT/'scripts/prospective_norm_turnover.py','externally_subsample')
    stats=load_function(ROOT/'scripts/prospective_norm_turnover.py','pair_statistics')
    frozen=read_jsonl(ROOT/'results/prospective_validation/frozen_predictions.jsonl')
    for family,seed,walkseed,suboffset in [('barabasi_albert',101,20101,60000),('powerlaw_cluster',201,30201,70000),('netscience',301,40301,80000)]:
        if family=='barabasi_albert': graph=nx.barabasi_albert_graph(600,3,seed=seed)
        elif family=='powerlaw_cluster': graph=nx.powerlaw_cluster_graph(600,3,0.35,seed=seed)
        else:
            graph=nx.Graph(nx.read_gml(ROOT/'are_angles_important/netscience/netscience.gml'))
            graph=nx.convert_node_labels_to_integers(graph.subgraph(max(nx.connected_components(graph),key=len)).copy(),ordering='sorted')
        _,neighbors,degree=exact.graph_arrays(graph)
        walks,counts=sample(neighbors,degree/degree.sum(),len(degree)*300,5,np.random.default_rng(walkseed))
        for idx,t in enumerate((3e-4,1e-3,3e-3)):
            retained=thin(walks,exact.gensim_keep_probability(counts/counts.sum(),t),suboffset+10*seed+idx)
            pairs,kl,tokens=stats(retained,len(degree))
            target=[r for r in frozen if r['family']==family and r['replicate']==seed and r['threshold']==t]
            report['target_feature_regeneration'].append({'family':family,'replicate':seed,'threshold':t,
              'degree_equal':np.array_equal(degree,[r['degree'] for r in target]),
              'positive_pairs_equal':np.array_equal(pairs,[r['realized_positive_pairs'] for r in target]),
              'tokens_equal':np.array_equal(tokens,[r['retained_tokens'] for r in target]),
              'kl_max_absolute_difference':float(np.max(np.abs(kl-np.array([r['context_kl'] for r in target]))))})
        print('target features',family,flush=True)
    (directory/'empirical_provenance.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
