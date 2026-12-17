import numpy as np
W='<scratch>/round/wt/results/step0/runs/'
for s in range(5):
    r=np.load(W+f'blog_B_s{s}.npz'); print('blog_B seed',s,'kept',len(r['x']),'of 10312 ->',round(1-len(r['x'])/10312,4),'removed; vocab before cutoff',int(r['vocabulary_before_cutoff']))
