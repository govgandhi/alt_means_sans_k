"""Build reviewed clustering coverage and notebook source index from the original inventory.
Run python3 finalize_clustering_coverage.py after extract_clustering.py. Does not run notebooks.
"""
from pathlib import Path
import json
import hashlib

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
path = OUT / 'coverage_clustering.json'
manifest = json.loads(path.read_text())
assignments = {
0:['C01','C12'],1:['C02','C12'],2:['C12'],3:['C01','C02','C10','C12'],4:['C12'],5:['C12'],6:['C12'],7:['C12'],8:['C12'],9:['C02','C12'],10:['C05','C12'],11:['C05','C12'],12:['C05','C12'],13:['C12'],14:['C12'],15:['C10'],16:['C10'],17:['C10'],18:['C10'],19:['C02'],20:['C01','C12'],21:['C03','C04'],22:['C10'],23:['C04'],24:['C02'],25:['C11'],26:['C03'],27:['C12'],28:['C11'],29:['C11'],30:['C11'],31:['C08'],32:['C08'],33:['C09'],34:['C02'],35:['C03'],36:['C05'],37:['C09'],38:['C07'],39:['C07'],40:['C06'],41:[],42:['C09'],43:['C07'],44:['C09'],45:['C09'],46:['C09'],47:[],48:['C01','C02','C12'],49:['C12'],50:['C01','C12']}
notes = {
0:'Implementation and example with nonmonotone execution counts/mixed outputs; archive source duplicate.',1:'Historical mixing sweep, external data; trace archive text separately.',2:'Generation/loading prototype; no independent scientific result.',3:'Method additions; method loop comparison uses == not assignment; broad benchmarking unfair oracle/default choices.',4:'HDBSCAN smoke test on make_blobs, no transferable result.',5:'Parallel scoring pipeline logs and plots; mutable external dependencies.',6:'LFR generation failed with missing network.dat; no result on cause.',7:'Single density-method smoke comparison; no tuned benchmark.',8:'Interrupted generation/scoring; filename not source parameters.',9:'Current parameters/output-folder/table disagree; retain only provenance warning.',10:'Normalized embedding re-evaluation; missing CSV and stale result table.',11:'Variant of normalized re-evaluation; source k5; missing CSV and stale table.',12:'Variant of normalized re-evaluation; source k50; missing CSV and stale table.',13:'Serial debugging; parameters/output folder and returned status disagree.',14:'Parallel debugging; no controlled serial/parallel scientific comparison.',15:'Dimension design and surviving artifact, external CSV absent.',16:'Later embedding family dispatch; artifact survives, CSV absent.',17:'Walk-length design; parameter-specific graph draws; incomplete run.',18:'Window design; parameter-specific graph draws; no causal fixed-graph test.',19:'Three explicit tau2 score pairs; fresh graph each, no replications.',20:'Annotated implementation; no additional independent experiment.',21:'Negative classifier ratio table and split-centroid diagnostics retained.',22:'Abstract composition of earlier external CSVs; no independent replication.',23:'Split diagnostics largely repeat N21 with inconsistent current graph parameters.',24:'57 scores each proposed and kmeans survive; exact dictionaries extracted.',25:'Line-graph multiplex prototype; no retained quantitative recovery score.',26:'25-condition resolution grid survives; execution-state graph parameters uncertain.',27:'Unexecuted generation scaffold, not completed workflow.',28:'Dog image loading/inspection, no clustering claim.',29:'Dog image embedding prototype; label alignment and normalization unresolved.',30:'Text pilot blocked by missing embeddings and invalid sparse labels.',31:'Heuristic pair-purity and score observations; plot sweep but not threshold theorem.',32:'Copy of heuristic analysis, no distinct implemented Potts objective.',33:'Unseeded sphere/ring examples; ring failure visually inspected.',34:'Out-of-box helper import/global-state failures; one proposed score but no matched comparator.',35:'Fixed-intercept/custom-gradient unsuccessful; no validated classifier improvement.',36:'200 explicit paired cosine-normalized/raw-dot scores; good narrow comparison, final composite mislabels raw dot as Euclidean.',37:'Custom metric kmeans violates some update objectives; toy plot inspected.',38:'Metric correlations/distributions; overlap-support error; no raw arrays.',39:'SBM size/dimension/family distribution exploration; stale labels in later cells.',40:'Fixed-seed nearest-neighbor example rerun; dimensional projection saved matrices audited.',41:'Single empty cell; no result.',42:'Custom metric comparison; outlier classification uses arbitrary label IDs.',43:'Correlation/distribution duplicate lineage; source/output size conflict.',44:'Invalid aggregate cosine matrix indexing; no fair metric conclusion.',45:'Custom metric SBM illustration; no raw numerical result beyond plot.',46:'Metric-kmeans sweeps executed per logs; missing external result CSV; objective/selection bugs.',47:'Incomplete broken plot, no saved result.',48:'Older implementation/path variant of mixing sweep, not extra replication.',49:'Older generation/path variant, no independent result.',50:'Cell sources identical to N00, not independent evidence.'}
selected_images = {'33_cell6_out1.png','36_cell8_out0.png','31_cell24_out0.png','37_cell4_out0.png'}
all_source_hashes = {}
for index, item in enumerate(manifest['notebooks']):
    nb = json.loads((ROOT/item['path']).read_text())
    duplicate_cells = []
    for cell_index, cell in enumerate(nb['cells']):
        source = ''.join(cell.get('source',[]))
        digest = hashlib.sha256(source.encode()).hexdigest()
        if digest in all_source_hashes and source.strip(): duplicate_cells.append({'cell':cell_index,'same_source_as':all_source_hashes[digest]})
        else: all_source_hashes[digest] = [item['path'],cell_index]
    item.update({'notebook_index':index,'cells_inspected':list(range(len(nb['cells']))),'saved_output_available':any(c.get('outputs') for c in nb['cells']),'cells_with_saved_outputs':[i for i,c in enumerate(nb['cells']) if c.get('outputs')],'saved_execution_counts':[c.get('execution_count') for c in nb['cells']],'parcel_ids':assignments[index],'disposition':notes[index],'inspection_depth':'All cell sources and saved text/error outputs extracted; substantive source and output review, repeated helper/plotting cells traced by source lineage. Only selected figures visually verified; full notebook not rerun.','source_duplicate_cells':duplicate_cells,'images_visually_inspected':[p for p in item['images'] if Path(p).name in selected_images],'training_reproduced':False})
manifest['scope'] = '51 notebook files: 48 in date interval 20231030–20250114 inclusive, 3 archive copies/variants; excludes modern results assigned to other audit agents.'
manifest['scope_counts'] = {'notebooks':len(manifest['notebooks']),'cells':sum(i['cells'] for i in manifest['notebooks'])}
manifest['files'] = []
paths = [ROOT/'scripts'/f for f in ['clustering_methods.py','clustering_method_metric_change.py','similarity_scores.py','nets_and_embeddings.py','plotting.py']]
paths += [p for p in ROOT.glob('notebooks/*/*.py') if '20231030' <= p.parent.name[:8] <= '20250114']
paths += [p for p in (ROOT/'archive/kmeans').rglob('*') if p.is_file() and p.suffix != '.ipynb']
paths += [p for p in (ROOT/'workflow').rglob('*') if p.is_file() and '.git' not in p.parts]
paths += [p for p in (ROOT/'figs').rglob('*') if p.is_file()]
paths += [p for p in (ROOT/'results').glob('Changing*/*') if p.is_file()]
viewed = {'results/Changing Embedding Dimension/nodes_1000_mu_3.0_k_50.png','results/Changing Embedding Method/nodes_1000_mu_3.0_k_50.png','figs/Abstract/figure_abstract.png'}
for p in sorted(set(paths)):
    rel = str(p.relative_to(ROOT)); source = p.suffix in ['.py','.txt','.md','.yaml','.tex'] or p.name in ['Snakefile','Makefile','install.sh','LICENSE']
    disposition = ('Visual artifact inspected; source lineage discussed in C10.' if rel in viewed else 'Associated figure inventoried and linked to producing notebook; not independently digitized/visually verified.') if not source else ('Template/metadata, no independent research result.' if rel.startswith('workflow/') else 'Source inspected; helper/variant lineage traced; findings covered by referenced parcels.')
    ids = ['C12'] if source else ['C10']
    if 'metric' in rel.lower() or rel.startswith('figs/Draft'): ids = ['C05','C06','C07','C09']
    if 'mixing_parameter_testrun.txt' in rel: ids = ['C02']; disposition = 'All 21 rows read and machine-extracted; provenance provisional.'
    manifest['files'].append({'path':rel,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size,'parcel_ids':ids,'inspection_depth':disposition})
manifest['excluded'] = [{'path':'notebooks/20240513_changing_binary_classifier/Logistic-Regression-From-Scratch-main','reason':'Vendored demonstration package internals excluded; notebook use and failure audited.'},{'path':'archive/kmeans vendored git submodules','reason':'External/vendor internals excluded from original-work scope.'},{'path':'results/{norm_frequency_simulation,exact_center_exposure,negative_sampling_control,gensim_threshold_sweep,turnover_surface,prospective_validation}','reason':'Modern theory/training investigation assigned to parent/other audit agents.'},{'path':'/nobackup/gogandhi/alt_means_sans_k/data and /data/sg/authordynamics','reason':'External HPC inputs referenced by notebooks, not available locally for rerun.'}]
path.write_text(json.dumps(manifest,indent=2))
report = OUT/'parcels_clustering.md'
s = report.read_text().split('## Notebook source index')[0]
s += '\n## Notebook source index\n\n'
for i,item in enumerate(manifest['notebooks']):
    s += f'- N{i:02d}: [{item["path"]}](<{ROOT/item["path"]}>). {item["disposition"]}\n'
s += '\n## Audit output links\n\n'
for name in ['coverage_clustering.json','clustering_checks.json','clustering_normalization_200_pairs.csv','clustering_normalization_summary.csv','clustering_classifier_ratio.csv','clustering_resolution_grid.csv','clustering_legacy_mu.csv','check_clustering_parcels.py','extract_clustering.py']:
    s += f'- [{name}](<{OUT/name}>)\n'
report.write_text(s)
print(manifest['scope_counts'], 'associated files',len(manifest['files']))
