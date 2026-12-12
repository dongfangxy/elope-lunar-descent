"""Post-submission matched controls. Use only the 28 development tracks."""
import sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'project'
EXP = ROOT/'experiment_archive/2026-12-12/exp18-dynamics-bundle'
sys.path.insert(0,str(EXP/'code'))
from data18 import OUT, path, csvout, dump
from predict18 import aligned, solve, combine
from terrain import local_depth
from solver import fit
import thinning18
def controls(i):
    with np.load(OUT/'refined_train.npz') as f:
        v=f[f'v{i}']; p={s:f[f's{s}_{i}'] for s in (2,3,6)}
    outputs={}
    for key in ('full','no_depth','isotropic','no_slope','unshifted','no_burn','no_pixels','single3'):
        t,R,h=aligned(i,0 if key=='unshifted' else .1)
        arms={}
        for s,q in p.items():
            if key=='single3' and s!=3:continue
            if key=='no_pixels': q=q[:0]
            dep=None if key in ('no_depth','no_pixels') else local_depth(t,R,h,q,v)
            arms[s]=fit(t,R,h,q,v,stride=s,parallel=1 if key=='isotropic' else .25,
                        slope=0 if key=='no_slope' else .02,noise=.12,burn=0 if key=='no_burn' else .25,
                        tv=1.,depth=dep)[0]
        outputs[key]=arms[3] if key=='single3' else combine(arms)
    return outputs

def thin(pair):
    rep,i=pair
    thinning18.SEED=20261212+1000*rep
    meta,values=thinning18.run(i)
    return meta,values['multi'],values['surface']

if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        rows=list(ex.map(controls,range(28)))
        preds={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        with np.load(OUT/'pred_train.npz') as f:
            np.testing.assert_allclose(preds['full'],f['multi'],rtol=0,atol=1e-7)
            np.testing.assert_allclose(preds['single3'],f['surface'],rtol=0,atol=1e-7)
        np.savez_compressed(HERE/'matched.npz',**preds)
        print('matched arms verified',flush=True)
        for r in range(5):
            rows=list(ex.map(thin,[(r,i) for i in range(28)]))
            vv={k:np.stack([row[j] for row in rows]) for j,k in [(1,'multi'),(2,'surface')]}
            if r==0:
                with np.load(OUT/'thinned.npz') as f:
                    np.testing.assert_allclose(vv['multi'],f['multi'],rtol=0,atol=1e-7)
            np.savez_compressed(HERE/f'thin{r}.npz',**vv,counts=np.array([m['kept'] for m,_,_ in rows]))
            print('thin',r,flush=True)
