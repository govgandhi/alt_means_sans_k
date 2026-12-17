"""R2 check: node-weighted (not max-over-bins) excess over the optimum on the expected BA graph, reused vs fresh."""
import json, numpy as np
W='<scratch>/round/wt/'
opt=json.load(open(W+'results/step0/optimum_ba.json'))
for c in ('A','B','SW'):
    lv=[r['level']['gensim'] for r in opt['settings'][c]['runs']]
    row=[]
    for folder in ('runs','runs_fresh'):
        ex=[np.load(W+f'results/step0/{folder}/ba_{c}_s{s}.npz')['balanced_norm'].mean()/lv[s]-1 for s in range(5)]
        row.append((100*np.mean(ex),100*np.std(ex,ddof=1)))
    print(f'{c}: node-mean excess reused {row[0][0]:.1f}% (sd {row[0][1]:.2f}), fresh {row[1][0]:.1f}% (sd {row[1][1]:.2f}); fresh/reused = {row[1][0]/row[0][0]:.2f}')
