"""Create audited coverage manifest from the deterministic notebook extraction.
Run: python3 research_notes/'Repository evidence parcels'/build_geometry_coverage.py
Only writes this audit's coverage JSON. Human-reviewed dispositions below are explicit.
"""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent

def disposition(path: str) -> tuple[list[str],str]:
 if path.endswith('Untitled.ipynb'):return [],'Empty notebook; no result.'
 if path.startswith('are_angles'):return ['G11'],'Angular-sync method or saved node2vec/Mercator comparison; signed/unsigned phase distinction and missing inputs stated.'
 if '20250210' in path:return ['G01','G02','G05'],'Custom training prototypes; controlled performance inference blocked by implementation/state issues; sphere identities retained.'
 if '20250219' in path:return ['G02','G03'],'Crossed metric design; quantitative matching-metric inference blocked; copies/saved aggregates not independent evidence.'
 if '20250312' in path:return ['G04'],'Effective-rank/PCA diagnostic saved plots and example; Gaussian calculation reproduced, network embeddings missing.'
 if 'Ring of Stars' in path:return ['G06'],'Saved structural-role norm observation, graph fixture; no independent training reproduction.'
 if 'Core-Periphery Example' in path:return ['G07'],'Saved role/community partition example; unseeded and no isolated radial intervention.'
 if 'DSBM Example' in path:return ['G08'],'Saved heterogeneous block example; clipped probability caveat and copied invalid stars t-test excluded.'
 if '20250512' in path:return ['G01','G02','G05'],'Saved LFR pair-AUC and sphere comparison, or batch code; no independent training reproduction.'
 if 'DBSM testing' in path:return ['G01','G09'],'Core-periphery direction/radius ablation; saved interpretable tables, missing checkpoints and training confounds.'
 if 'Testing Spherical training' in path:return ['G01','G09'],'Probe design and unit-norm control; difficult-SBM empirical inference blocked by v3/v2 mismatch and asymmetric generation.'
 if 'Norms and Degree' in path:return ['G10'],'Mechanistic exploratory diagnostics; early saved calculations distinguished from uninitialized block-LSE and unrun rewiring analysis.'
 if '20251106' in path:return ['G12','G13'],'Exact walk-kernel identity; valid saved SVD subspace calculation separated from invalid nonsymmetric eigh output.'
 raise ValueError(path)

def main() -> None:
 extracted=json.loads((OUT/'coverage_geometry_extraction.json').read_text());notebooks=[];seen={}
 inspected_images={('notebooks/20250312_why_cosine/Effective rank hypothesis.ipynb',5),('notebooks/20250312_why_cosine/Effective rank hypothesis.ipynb',10),('notebooks/20250219_changing_n2v_metric/Plotting Results - new.ipynb',1),('notebooks/20250512_what_does_node2vec_encode/Ring of Stars Example.ipynb',2)}
 for e in extracted:
  path=e['path'];nb=json.loads((ROOT/path).read_text());ids,desc=disposition(path);dup=[]
  for i,c in enumerate(nb['cells']):
   src=''.join(c.get('source',[])).strip()
   if src and src in seen:dup.append({'cell':i,'same_source_as':seen[src]})
   elif src:seen[src]={'path':path,'cell':i}
  notebooks.append({'path':path,'sha256':e['sha256'],'cells_inspected':list(range(len(e['cells']))),'cell_count':len(e['cells']),'inspection':'All source cells; every saved output record extracted and reviewed as text/table/error, with repetitive progress streams summarized. Image claims only from explicitly inspected images or directly extracted Plotly series. Training not rerun.','output_availability':{'cells_with_outputs':[c['index'] for c in e['cells'] if c['outputs']],'cells_with_images':[c['index'] for c in e['cells'] if any(any(m.startswith('image/') for m in o['mime']) for o in c['outputs'])],'image_cells_visually_inspected':[i for p,i in sorted(inspected_images) if p==path],'errors':[{'cell':c['index'],'error':o['error']} for c in e['cells'] for o in c['outputs'] if o['error']]},'parcel_ids':ids,'disposition':desc,'exact_source_duplicates':dup,'extract':e['extract']})
 scripts=[]
 for path,ids,desc in [
 ('notebooks/20250210_modding_node2vec/skipgram_ops.cpp',['G02'],'Own C++ scoring extension: beta scales both scores but wrapper .item detaches beta gradient.'),
 ('notebooks/20250512_what_does_node2vec_encode/spherical_n2v.py',['G02','G05'],'Batch-generation script; no explicit manifold flag and historical package default missing.'),
 ('notebooks/20260121_DCSBM_proof/generate_plots.py',['G13'],'Excluded empirical inference: largest-component node-ID mismatch and stationary/Fiedler selection issue.'),
 ('archive/notebooks/laplacian_n2v_theory/01_foundations.py',['G12','G13'],'Exact operator relation retained; transformed-basis principal-angle calculation invalid without orthonormalization.'),
 ('archive/notebooks/laplacian_n2v_theory/run_test.py',['G12','G13'],'Original-space SVD comparison distinct from column-normalized transformed-space calculation; saved arrays unavailable.'),
 ('archive/notebooks/laplacian_n2v_theory/train_n2v.sh',['G13'],'Training helper, no independent result.'),
 ('archive/notebooks/laplacian_n2v_theory/HONEST_ASSESSMENT.md',['G13'],'Later qualification of earlier empirical claims; not new evidence.'),
 ('archive/notebooks/laplacian_n2v_theory/RIGOROUS_RESULTS.md',['G13'],'Historical overstatement; not proof of trained-norm law.'),
 ('archive/notebooks/laplacian_n2v_theory/SUMMARY.md',['G13'],'Historical summary superseded in interpretation by explicit limitations.'),
 ('archive/notebooks/laplacian_n2v_theory/plan.md',['G12','G13'],'Planning document, not completed theory proof.'),
 ('research_notes/issue28_spectral_transfer/check_transfer.py',['G14','G15'],'Original exact/symbolic checks rerun via audit wrapper without overwriting source output.'),
 ('research_notes/issue28_spectral_transfer/check_transfer.json',['G14','G15'],'Saved checks compared to audit reproduction.'),
 ('research_notes/issue28_spectral_transfer/findings.md',['G14','G15'],'Parameter translation, attributed concentration specialization, exact counterexample and first-order radial identity.')]:
  p=ROOT/path;scripts.append({'path':path,'exists':p.exists(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None,'parcel_ids':ids,'disposition':desc})
 plotfiles=[p['path'] for p in json.loads((OUT/'geometry_plotly_series.json').read_text())]
 result={'scope':'36 notebooks from 20250210 onward plus are_angles_important and theory/helper scripts; zero-based cells. Other notebook families audited separately.','notebook_count':len(notebooks),'cell_count':sum(n['cell_count'] for n in notebooks),'notebooks':notebooks,'relevant_own_scripts_and_notes':scripts,'saved_html_series_extracted':plotfiles,'duplicates_and_superseded':['What does n2v encode? copy.ipynb repeats original source; not independent replication.','Nine February metric notebook variants share implementation/source and often exact output; source-level duplicates listed per notebook.','Old and new plotting notebooks use different cosine embedding paths; their differing aggregate HTMLs must not be pooled.','Blank-source saved plots/tables have no recoverable execution configuration and are not independent evidence.','January 2026 generate_plots.py figure is excluded due alignment/selection errors; historical spectral summary claims are not proofs.'],'missing_inputs':['/nobackup/gogandhi and /l/research HPC LFR graph NPZ, community CSV, embedding PKL and per-run clustering TXT files','Historical installed node2vecs/TorchNode2Vec package implementations and training manifests','emb_ckpts_v2, emb_ckpts_v3, emb_ckpts_cp_big and emb_ckpts_cp_med arrays','Mercator .inf_coord files and verified node-ID mapping','laplacian_n2v_theory matrices.npz and embeddings.npz claimed by summaries but absent','Original graph, E and context matrices for November spectral notebook'],'excluded_vendored_code':[{'path':'libs/node2vec','reason':'Uninitialized submodule, no files to inspect','gitlink':'79b9c74826b6251424d7743df72ccf4a7910af61'},{'path':'are_angles_important/mercator','reason':'Uninitialized external submodule; not project-owned algorithm','gitlink':'8ce3665cfae51424553da2b79ec03816930a2914'},{'path':'libs/libs_for_gensim/community-detection-via-neural-embedding','reason':'Uninitialized external dependency, not inspected as own contribution'}],'reproduction_scripts':['inspect_geometry.py','compact_geometry.py','inspect_geometry_plots.py','verify_geometry.py','build_geometry_coverage.py'],'verification_output':'geometry_verification.json','no_original_artifacts_modified':True}
 (OUT/'coverage_geometry.json').write_text(json.dumps(result,indent=2)+'\n');print(f'{len(notebooks)} notebooks; {result["cell_count"]} cells; {len(scripts)} scripts/notes; {len(plotfiles)} HTMLs')
if __name__=='__main__':main()
