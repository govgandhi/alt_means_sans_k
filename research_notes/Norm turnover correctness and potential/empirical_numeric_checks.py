"""Bounded numerical checks of original SGNS updates and balanced norms.

Inputs: original exact-exposure module. Output: empirical_numeric_checks.json.
Run: python3 'research_notes/Norm turnover correctness and potential/empirical_numeric_checks.py'
Uses NumPy 2.4.1 and SciPy 1.17.1 in the recorded audit environment. Seeds below
are test parameters, not empirical scientific parameters. Production files and
frozen results remain untouched. Finite differences verify a log-likelihood,
independently of the original analytic gradient implementation.
"""
from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from simulate_exact_center_exposure import Config, train_sgns, balanced_left_norm


def main() -> None:
    config=replace(Config(),dimension=2,epochs=3,batch_size=6,negatives=2,learning_rate=0.025,min_learning_rate=0.0025)
    centers=np.array([0,0,0,1,2,2]);contexts=np.array([1,1,2,0,1,1]);noise=np.array([0.2,0.5,0.3]);seed=177
    actual_u,actual_v=train_sgns(centers,contexts,noise,config,seed)
    rng=np.random.default_rng(seed);u=rng.uniform(-0.5/config.dimension,0.5/config.dimension,(3,2));v=np.zeros((3,2));order=np.arange(6)
    step=1e-5
    for epoch in range(config.epochs):
        rng.shuffle(order);negative=rng.choice(3,(6,2),p=noise)
        def objective(x: np.ndarray, y: np.ndarray) -> float:
            total=0.0
            for b,pair in enumerate(order):
                center=centers[pair];context=contexts[pair]
                total-=float(np.logaddexp(0,-x[center]@y[context]))
                for neg in negative[b]: total-=float(np.logaddexp(0,x[center]@y[neg]))
            return total
        gu=np.zeros_like(u);gv=np.zeros_like(v)
        for index in np.ndindex(u.shape):
            plus=u.copy();minus=u.copy();plus[index]+=step;minus[index]-=step
            gu[index]=(objective(plus,v)-objective(minus,v))/(2*step)
            plus=v.copy();minus=v.copy();plus[index]+=step;minus[index]-=step
            gv[index]=(objective(u,plus)-objective(u,minus))/(2*step)
        rate=config.learning_rate+epoch/(config.epochs-1)*(config.min_learning_rate-config.learning_rate)
        u+=rate*gu;v+=rate*gv
    rng=np.random.default_rng(188);u0=rng.normal(size=(11,4));v0=rng.normal(size=(11,4))
    transform=np.diag([0.2,0.6,2.0,4.0]);u1=u0@transform;v1=v0@np.linalg.inv(transform).T
    left,singular,_=np.linalg.svd(u0@v0.T,full_matrices=False)
    direct=np.linalg.norm(left*np.sqrt(singular)[None,:],axis=1)
    report={'finite_difference_sgns_center_max_error':float(np.max(np.abs(actual_u-u))),
      'finite_difference_sgns_context_max_error':float(np.max(np.abs(actual_v-v))),
      'balanced_vs_full_svd_max_error':float(np.max(np.abs(balanced_left_norm(u0,v0)-direct))),
      'balanced_gauge_invariance_max_error':float(np.max(np.abs(balanced_left_norm(u0,v0)-balanced_left_norm(u1,v1)))),
      'raw_norm_change':float(np.max(np.abs(np.linalg.norm(u0,axis=1)-np.linalg.norm(u1,axis=1))))}
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
