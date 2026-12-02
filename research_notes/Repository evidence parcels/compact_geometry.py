"""Create readable companion extracts, suppressing only progress bars and large MIME payloads."""
from pathlib import Path
import json,re
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent/'geometry_compact'; O.mkdir(exist_ok=True)
for e in json.loads((O.parent/'coverage_geometry_extraction.json').read_text()):
 n=json.loads((R/e['path']).read_text()); lines=[e['path']]
 for i,c in enumerate(n['cells']):
  lines += [f'\nCELL {i} {c["cell_type"]} exec={c.get("execution_count")}', ''.join(c.get('source',[]))]
  for j,o in enumerate(c.get('outputs',[])):
   if 'text' in o:
    t=''.join(o['text']); t=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',t)
    ls=[x for x in t.splitlines() if x.strip() and not re.search(r'%\||it/s|s/it|\?it/s|[━▁▂▃▄▅▆▇█▉▊▋▌▍▎▏]',x)]
    if ls: lines += ['OUTPUT '+str(j), '\n'.join(ls)]
   if 'ename' in o: lines += ['ERROR '+o['ename']+': '+o.get('evalue','')]
   d=o.get('data',{})
   if 'text/plain' in d: lines+=['PLAIN '+''.join(d['text/plain'])]
   if 'application/vnd.plotly.v1+json' in d:
    p=d['application/vnd.plotly.v1+json']; lines+=['PLOTLY '+json.dumps({'title':p.get('layout',{}).get('title'),'annotations':p.get('layout',{}).get('annotations'), 'traces':[{k:v for k,v in tr.items() if k in ['name','type','xaxis','yaxis']} for tr in p.get('data',[])]})]
   if any(k.startswith('image/') for k in d):lines += ['IMAGE '+e['path']+f' cell{i} output{j}']
 (O/(e['path'].replace('/','__')+'.txt')).write_text('\n'.join(lines))

seen={}
for e in json.loads((O.parent/'coverage_geometry_extraction.json').read_text()):
 n=json.loads((R/e['path']).read_text()); lines=[e['path']]
 for i,c in enumerate(n['cells']):
  src=''.join(c.get('source',[])); key=src.strip()
  lines.append(f'CELL {i} exec={c.get("execution_count")}')
  if key in seen: lines.append('EXACT SOURCE DUPLICATE '+seen[key])
  else:
   seen[key]=e['path']+f' cell{i}'
   lines.append(src)
  for j,o in enumerate(c.get('outputs',[])):
   text=''.join(o.get('text',[])) or ''.join(o.get('data',{}).get('text/plain',[]))
   ls=[x for x in text.splitlines() if x.strip() and not re.search(r'%\||it/s|s/it|Completed Run|[━▁▂▃▄▅▆▇█▉▊▋▌▍▎▏]',x)]
   if len(ls)>30: ls=ls[:10]+['[long output retained in full extract]']+ls[-10:]
   if ls: lines += ['OUTPUT '+str(j), '\n'.join(ls)]
   if 'ename' in o: lines.append('ERROR '+o['ename']+': '+o.get('evalue',''))
   if any(k.startswith('image/') for k in o.get('data',{})): lines.append('IMAGE')
 (O/(e['path'].replace('/','__')+'.review.txt')).write_text('\n'.join(lines))
