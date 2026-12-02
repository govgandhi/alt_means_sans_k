"""Extract stored Plotly series and make image contact sheets; never rerun science.
Run: python3 research_notes/'Repository evidence parcels'/inspect_geometry_plots.py
Needs Pillow and NumPy. Inputs are tracked notebooks/HTML and inspect_geometry.py PNGs.
"""
from pathlib import Path
import base64, json, re
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
EX=OUT/'geometry_extracts'
plots=[]
for parent in ['notebooks/20250219_changing_n2v_metric','notebooks/20250512_what_does_node2vec_encode']:
 for p in sorted((ROOT/parent).rglob('*.html')):
  text=p.read_text(); decoder=json.JSONDecoder()
  for match in re.finditer(r'Plotly\.newPlot\(\s*"[^"]+"\s*,\s*',text):
   try:
    traces,end=decoder.raw_decode(text[match.end():]); rest=text[match.end()+end:].lstrip(' ,\n')
    layout,_=decoder.raw_decode(rest)
   except (ValueError,TypeError): continue
   for tr in traces:
    for key in ('x','y'):
     val=tr.get(key)
     if isinstance(val,dict) and 'bdata' in val:
      tr[key]=np.frombuffer(base64.b64decode(val['bdata']),dtype=val['dtype']).tolist()
   plots.append(dict(path=str(p.relative_to(ROOT)),title=layout.get('title'),annotations=layout.get('annotations'),traces=traces))
(OUT/'geometry_plotly_series.json').write_text(json.dumps(plots,indent=2))
summary=[]
for p in plots:
 summary.append(p['path']+' '+str(p['title']))
 for t in p['traces']:
  if t.get('name') and t.get('fill')!='toself':
   xy=list(zip(t.get('x',[]),t.get('y',[])))
   pick=[z for z in xy if z[0] in [.1,.3,.5,.7,.9]]
   summary.append(str((t.get('name'),t.get('xaxis'),t.get('yaxis'),pick)))
(OUT/'geometry_plotly_summary.txt').write_text('\n'.join(summary))
images=sorted(EX.glob('*.png'))
index=[]
for offset in range(0,len(images),12):
 canvas=Image.new('RGB',(1800,4*420),'white'); draw=ImageDraw.Draw(canvas)
 for j,p in enumerate(images[offset:offset+12]):
  im=Image.open(p).convert('RGB'); im.thumbnail((580,370))
  x=(j%3)*600;y=(j//3)*420
  canvas.paste(im,(x,y+45)); label=p.name.replace('notebooks__','')
  draw.text((x+5,y+2),label[:75]+'\n'+label[75:],fill='black')
  index.append(dict(image=p.name,contact_sheet=f'geometry_contact_{offset//12:02d}.jpg'))
 canvas.save(OUT/f'geometry_contact_{offset//12:02d}.jpg')
(OUT/'geometry_image_index.json').write_text(json.dumps(index,indent=2))
print(f'{len(plots)} Plotly figures; {len(images)} PNG outputs; {(len(images)+11)//12} contact sheets')
