"""Extract auditable legacy outputs and reproduce the small fixed-seed neighbor example.
Run: /private/tmp/pre-issue17-fixed-env/bin/python check_clustering_parcels.py
Inputs: original notebooks and archive text; outputs: clustering_checks.json and CSVs.
No model training or source edits. numpy is the only non-stdlib dependency.
"""
from pathlib import Path
import ast
import csv
import json
import re
import platform
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MANIFEST = json.loads((OUT / 'coverage_clustering.json').read_text())['notebooks']

def notebook(index: int) -> dict:
    return json.loads((ROOT / MANIFEST[index]['path']).read_text())

def output(index: int, cell: int) -> str:
    return '\n'.join(''.join(o.get('text', o.get('data', {}).get('text/plain', ''))) for o in notebook(index)['cells'][cell].get('outputs', []))

def write_csv(name: str, header: list[str], rows: list) -> None:
    with (OUT / name).open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

pairs = [[int(run), float(mu), float(cos), float(dot)] for run, mu, cos, dot in re.findall(r'with esim (\d+),([\d.]+),([-+\deE.]+),([-+\deE.]+)', output(36, 7))]
assert len(pairs) == 200 and len({(r[0], r[1]) for r in pairs}) == 200
write_csv('clustering_normalization_200_pairs.csv', ['run', 'mu', 'normalized_cosine_pipeline', 'raw_dot_pipeline'], pairs)
summary = []
for mu in sorted({r[1] for r in pairs}):
    a = np.array([r[2:] for r in pairs if r[1] == mu])
    assert len(a) == 10
    summary.append([mu, *a.mean(axis=0), float(np.mean(a[:, 0] - a[:, 1])), int(np.sum(a[:, 0] > a[:, 1])), int(np.sum(a[:, 0] == a[:, 1]))])
write_csv('clustering_normalization_summary.csv', ['mu', 'cos_mean', 'dot_mean', 'paired_difference_mean', 'cos_wins', 'ties'], summary)
ratio_lines = output(21, 7).splitlines()
ratios = []
for i in range(0, len(ratio_lines), 2):
    if not ratio_lines[i].strip(): continue
    counts = list(map(int, ratio_lines[i].split()))
    scores = list(map(float, ratio_lines[i + 1].split()))
    ratios.append(counts + scores)
write_csv('clustering_classifier_ratio.csv', ['positive_count', 'negative_count', 'kmeans_score', 'proposed_score', 'negative_fraction'], ratios)
grid = ast.literal_eval(output(26, 17).strip())
write_csv('clustering_resolution_grid.csv', ['nearest_neighbors', 'negative_fraction', 'score', 'predicted_clusters', 'runtime_seconds'], grid)
sadamori = {name: ast.literal_eval(output(24, c).strip()) for name, c in [('proposed', 6), ('kmeans', 7)]}
legacy = [list(map(float, line.split())) for line in (ROOT / 'archive/kmeans/mixing_parameter_testrun.txt').read_text().splitlines()]
write_csv('clustering_legacy_mu.csv', ['mu', 'kmeans', 'dbscan', 'optics', 'proposed'], legacy)
np.random.seed(42)
centers = np.array([[10, 10], [30, 10], [10, 30], [30, 30], [20, 20]])
x = np.vstack([c + np.random.randn(100, 2) * .5 for c in centers]).astype(np.float32)
u = x / np.linalg.norm(x, axis=1, keepdims=True)
scores = {'dot': x @ x[420], 'cosine': u @ u[420], 'euclidean': -np.sum((x - x[420]) ** 2, axis=1)}
indices = {key: np.argsort(-value)[:50] for key, value in scores.items()}
counts = {key: np.bincount(ids // 100, minlength=5).tolist() for key, ids in indices.items()}
overlaps = {f'{a}/{b}': len(set(indices[a]) & set(indices[b])) / len(set(indices[a]) | set(indices[b])) for a, b in [('dot', 'cosine'), ('dot', 'euclidean'), ('cosine', 'euclidean')]}
identity_error = float(np.max(np.abs(np.sum((u[:, None] - u[None, :]) ** 2, axis=2) - (2 - 2 * (u @ u.T)))))
assert identity_error < 2e-6
result = {'runtime': {'python': platform.python_version(), 'numpy': np.__version__}, 'sources': {str(i): MANIFEST[i]['path'] for i in [21, 24, 26, 36, 40]}, 'normalization_summary': summary, 'classifier_ratio': ratios, 'resolution_grid': grid, 'sadamori_saved_scores': sadamori, 'split_centroid_cosines_cell23': ast.literal_eval(output(21, 23).strip()), 'reproduced_toy_neighbors': {'source': MANIFEST[40]['path'], 'cell': 0, 'query_index': 420, 'top_n': 50, 'includes_self_if_selected': True, 'community_counts': counts, 'jaccard_overlap': overlaps, 'indices': {k: v.tolist() for k,v in indices.items()}, 'normalized_distance_identity_max_error': identity_error}, 'limits': 'Scores extracted from stored output, not training reruns; original labels/embeddings absent. Toy rankings rerun with NumPy float32 rather than FAISS.'}
(OUT / 'clustering_checks.json').write_text(json.dumps(result, indent=2))
print(json.dumps({'normalization_summary': summary, 'toy_counts': counts, 'toy_overlap': overlaps, 'identity_max_error': identity_error}, indent=2))
