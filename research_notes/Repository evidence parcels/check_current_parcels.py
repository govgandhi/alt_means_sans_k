"""Recompute modern evidence claims from retained records, without training.

Run with the repository's pinned numerical runtime:
  python3 check_current_parcels.py --source /path/to/combined/checkout
Outputs current_checks.json beside this script; input SHA256 hashes are included.
Legacy summary-only families are extracted explicitly, not treated as reruns.
Requires numpy and scipy (versions recorded). No original artifact is modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import spearmanr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    root = args.source.resolve()
    hashes: dict[str, str] = {}

    def read(relative: str) -> object:
        path = root / relative
        raw = path.read_bytes()
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        if path.suffix == '.csv':
            return list(csv.DictReader(raw.decode().splitlines()))
        if path.suffix == '.jsonl':
            return [json.loads(line) for line in raw.decode().splitlines()]
        return json.loads(raw)

    def bins(degree: list[float], values: list[float], edges: np.ndarray) -> dict:
        labels = np.digitize(np.log(degree), edges[1:-1], right=True)
        y = np.asarray(values)
        means = np.asarray([y[labels == k].mean() for k in np.unique(labels)])
        peak = int(means.argmax())
        return {'means': means.tolist(), 'peak': peak,
                'interior': bool(0 < peak < len(means)-1),
                'upper_gap': float(means[-1]-means[-2]),
                'high_low': float(means[-1]-means[0])}

    out: dict = {'source': str(root), 'packages': {'numpy': np.__version__, 'scipy': scipy.__version__}}
    origin = read('results/subsampling_origin/outcomes.csv')
    degree = [float(r['degree']) for r in origin if float(r['threshold']) == 0]
    edges = np.unique(np.quantile(np.log(degree), np.linspace(0, 1, 9)))
    origin_curves = []
    for threshold in sorted({float(r['threshold']) for r in origin}):
        for seed in range(5):
            rows = [r for r in origin if float(r['threshold']) == threshold and int(r['seed']) == seed]
            for response in ['raw_norm', 'balanced_norm']:
                origin_curves.append({'threshold': threshold, 'seed': seed, 'response': response,
                                      **bins([float(r['degree']) for r in rows], [float(r[response]) for r in rows], edges)})
    out['subsampling_curves_from_12000_node_rows'] = origin_curves
    trajectories = []
    for path in sorted((root/'results/training_trajectory/runs').glob('*.json')):
        run = read(str(path.relative_to(root)))
        graph = read('results/training_trajectory/'+run['graph_file'])
        final = run['snapshots'][-1]
        for response in ['raw_norm', 'balanced_norm']:
            trajectories.append({'seed': run['seed'], 'threshold': run['threshold'], 'schedule': run['schedule'],
                                 'response': response, 'epoch': final['epoch'], 'loss': final['expected_loss'],
                                 **bins(graph['degree'], final[response], edges)})
    out['trajectory_epoch20_from_node_readouts'] = trajectories
    forks = []
    for seed in range(5):
        base = f'results/window_training_exploration/schedule/seed{seed}'
        meta = read(base+'/metadata.json')
        for arm in ['floor', 'reheat']:
            run = read(base+'/'+arm+'.json')
            final = run['snapshots'][-1]
            forks.append({'seed':seed, 'arm':arm, 'loss': final['expected_loss'],
                          **bins(meta['degree'], final['balanced_norm'], edges)})
    out['forks_from_node_readouts'] = forks
    windows = read('results/norm_identifiability/empirical/nodes.json')
    window_results = []
    for window in [1, 2, 5, 10]:
        graph_gaps = []
        for seed in range(5):
            starts = []
            for row in windows:
                if row['window'] != window or row['seed'] != seed:
                    continue
                radius = np.asarray(row['radius'])
                norm = radius/np.sqrt(np.mean(radius**2))
                assert np.allclose(norm, row['normalized_radius'], rtol=1e-12, atol=1e-12)
                labels = np.asarray(row['bin'])
                means = [norm[labels==k].mean() for k in np.unique(labels)]
                starts.append(means[-1]-means[-2])
            graph_gaps.append(float(np.mean(starts)))
        window_results.append({'window': window, 'graph_upper_gaps': graph_gaps,
                               'mean': float(np.mean(graph_gaps)),
                               'graph_se': float(np.std(graph_gaps, ddof=1)/np.sqrt(5))})
    out['normalized_windows_from_24000_node_readouts'] = window_results
    exact = read('results/norm_identifiability/exact/exact.json')
    a, b = np.asarray(exact['positive_weights']), np.asarray(exact['negative_weights'])
    exact_rows = []
    for run in exact['runs']:
        rms_values = []
        for row in run['examples']:
            score = np.asarray(row['scores'])
            loss = float(np.sum(a*np.logaddexp(0,-score)+b*np.logaddexp(0,score)))
            u, s, _ = np.linalg.svd(score)
            radii = np.sqrt((u*u)@s)
            assert np.allclose(radii,row['balanced_radius'],rtol=1e-12,atol=1e-12)
            assert abs(loss-row['loss']) < 1e-12
            gap = loss-run['free_loss_infimum']
            assert gap < run['tolerance']
            rms_values.append(float(np.sqrt(np.mean(radii*radii))))
            exact_rows.append({'tolerance':run['tolerance'], 'profile':row['profile'], 'loss_gap':gap,
                               'rms':rms_values[-1], 'normalized_radius':(radii/rms_values[-1]).tolist()})
        assert max(rms_values)-min(rms_values)<1e-10
    out['exact_profiles_independent_svd_and_loss'] = exact_rows
    balance = read('results/factor_balance/summary.json')
    norm_errors = []
    for row in balance['conditions']:
        f = row['final']; raw, balanced = np.asarray(f['raw_norm']), np.asarray(f['balanced_norm'])
        relative = float(np.linalg.norm(raw-balanced)/np.linalg.norm(raw))
        maximum = float(np.max(np.abs(raw-balanced)/raw))
        assert abs(relative-f['relative_norm_l2_difference']) < 1e-12
        assert abs(maximum-f['maximum_node_relative_difference']) < 1e-12
        norm_errors.append({'seed': row['seed'], 'threshold':row['threshold'], 'relative_norm_error':relative,
                            'max_node_error':maximum, 'relative_gram_imbalance':f['relative_imbalance']})
    out['balance_norm_discrepancies_recomputed'] = norm_errors
    reval = read('results/negative_sampling_revalidation/outcomes.jsonl')
    pred = []
    for arm in ['retained','raw']:
        observed = [r[arm+'_raw_norm'] for r in reval]
        predicted = [r['predicted_'+arm+'_raw_norm'] for r in reval]
        groups = defaultdict(list)
        for r in reval: groups[(r['family'],r['threshold'])].append(r)
        correlations = [{'family':key[0], 'threshold':key[1], 'rho':float(spearmanr([r[arm+'_raw_norm'] for r in rows], [r['predicted_'+arm+'_raw_norm'] for r in rows]).statistic)} for key,rows in sorted(groups.items())]
        pred.append({'arm':arm, 'rows':len(reval), 'pooled_rho':float(spearmanr(observed,predicted).statistic),
                     'within_curve':correlations, 'within_median':float(np.median([r['rho'] for r in correlations]))})
    out['corrected_predictor_correlations_recomputed'] = pred
    out['legacy_summary_extractions_not_recomputed'] = {name:read(f'results/{name}/summary.json') for name in ['exact_center_exposure','turnover_surface','norm_frequency_simulation','gensim_threshold_sweep']}
    out['source_sha256'] = hashes
    destination = Path(__file__).with_name('current_checks.json')
    destination.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(f'Wrote {destination}; independently checked stored readouts, no retraining.')


if __name__ == '__main__':
    main()
