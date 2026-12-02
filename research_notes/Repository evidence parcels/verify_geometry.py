"""Bounded algebra verification for geometry parcels; no training or scientific sweep.
Run with Python 3.11+, numpy==2.4.1, sympy==1.14.0:
 python3 research_notes/'Repository evidence parcels'/verify_geometry.py
Inputs: explicit toy matrices below and repository issue28 check_transfer.py.
Outputs: geometry_verification.json. All random generators use seed 42.
"""
from pathlib import Path
import ast, importlib.util, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

def main() -> None:
 rng=np.random.default_rng(42)
 x=rng.normal(size=(12,4)); u=x/np.linalg.norm(x,axis=1,keepdims=True)
 cs=u@u.T; d2=((u[:,None]-u[None,:])**2).sum(axis=2)
 np.testing.assert_allclose(d2,2-2*cs,atol=1e-14)
 a=np.array([[0,1,1,0,0],[1,0,1,1,0],[1,1,0,0,1],[0,1,0,0,1],[0,0,1,1,0]],float)
 deg=a.sum(1); ds=np.diag(np.sqrt(deg)); di=np.diag(1/deg)
 t=di@a; s=a/np.sqrt(deg[:,None]*deg[None,:])
 c=sum(np.linalg.matrix_power(t,r) for r in range(1,5))@di
 ps=sum(np.linalg.matrix_power(s,r) for r in range(1,5))
 np.testing.assert_allclose(ds@c@ds,ps,atol=1e-14)
 np.testing.assert_allclose(s@np.sqrt(deg),np.sqrt(deg),atol=1e-14)
 phase=np.array([0.,.2,.7,1.1]);z=np.exp(1j*phase);h=np.outer(z,z.conj())-np.eye(4)
 val,vec=np.linalg.eigh(h);zz=vec[:,-1];zz=zz/np.abs(zz);zz*=np.exp(-1j*np.angle(np.vdot(z,zz)))
 np.testing.assert_allclose(zz,z,atol=1e-14)
 # Unsigned angular separations treated as oriented cycle differences need not close.
 theta=np.array([0.,.2,.7]);angles=np.arccos(np.cos(theta[:,None]-theta[None,:]));cycle=angles[0,1]+angles[1,2]+angles[2,0]
 assert abs(np.exp(1j*cycle)-1)>.1
 nb=json.loads((ROOT/'notebooks/20250312_why_cosine/Effective rank hypothesis.ipynb').read_text())
 module=ast.parse(''.join(nb['cells'][1]['source']));func=[n for n in module.body if isinstance(n,ast.FunctionDef)]
 ns={'np':np};exec(compile(ast.Module(body=func,type_ignores=[]),'effective_rank_notebook','exec'),ns)
 np.random.seed(42);rank=float(ns['compute_effective_rank'](np.random.randn(1000,64)))
 assert abs(rank-61.98788147473849)<1e-10
 path=ROOT/'research_notes/issue28_spectral_transfer/check_transfer.py'
 spec=importlib.util.spec_from_file_location('geometry_transfer_check',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
 transfer=m.run_checks(m.Config())
 result={'numpy_version':np.__version__,'metric_identity_max_error':float(np.max(abs(d2-(2-2*cs)))),'walk_congruence_max_error':float(np.max(abs(ds@c@ds-ps))),'noiseless_signed_phase_recovery_max_error':float(np.max(abs(zz-z))),'unsigned_phase_cycle_sum_radians':float(cycle),'effective_rank_gaussian_1000_by_64':rank,'issue28':transfer,'scope':'Algebra and exact finite examples only; does not verify empirical notebook training or cited concentration theorem'}
 (OUT/'geometry_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
