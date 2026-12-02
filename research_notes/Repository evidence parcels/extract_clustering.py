"""Extract every cell/output and embedded PNG for legacy clustering audit; run python3 this_file.py."""
from pathlib import Path
import json, re, hashlib, base64
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'clustering_extracted'
OUT.mkdir(exist_ok=True)
files = sorted(p for p in ROOT.glob('notebooks/*/*.ipynb') if '20231030' <= p.parent.name[:8] <= '20250114') + sorted(ROOT.glob('archive/kmeans/*.ipynb'))
manifest=[]
for no,p in enumerate(files):
    nb=json.loads(p.read_text()); dest=OUT/f'{no:02d}_{p.stem}.txt'; parts=[str(p.relative_to(ROOT))]; imgs=[]
    for i,c in enumerate(nb.get('cells', [])):
        parts.append(f'\n=== CELL {i} [{c["cell_type"]}] execution={c.get("execution_count")} ===\n'+''.join(c.get('source', [])))
        for j,o in enumerate(c.get('outputs', [])):
            parts.append(f'OUTPUT {j} {o.get("output_type")}')
            for k in ('text','traceback'):
                if k in o: parts.append(''.join(o[k]))
            for k,v in o.get('data', {}).items():
                if k=='image/png':
                    im=OUT/f'{no:02d}_cell{i}_out{j}.png'; im.write_bytes(base64.b64decode(''.join(v))); imgs.append(str(im.relative_to(ROOT))); parts.append(f'IMAGE {im.name}')
                elif k in ('text/plain','text/html','application/json'): parts.append(f'{k}: '+(''.join(v) if isinstance(v,list) else str(v)))
                else: parts.append(f'{k}: [data preserved in notebook]')
    dest.write_text('\n'.join(parts))
    manifest.append({'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'cells':len(nb.get('cells',[])),'dump':str(dest.relative_to(ROOT)),'images':imgs,'disposition':'pending full review'})
(Path(__file__).resolve().parent/'coverage_clustering_extraction.json').write_text(json.dumps({'notebooks':manifest,'excluded':['vendored Logistic-Regression-From-Scratch-main internals','archive/kmeans vendored submodule internals']},indent=2))
print('\n'.join(f'{i:02d} {x["cells"]:3d} {x["path"]}' for i,x in enumerate(manifest)))
