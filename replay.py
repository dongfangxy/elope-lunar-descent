"""Reconstruct all 93 estimates using the supplied fixed velocity priors and official ELOPE v1 data."""
from pathlib import Path
import subprocess,os,sys,hashlib
import numpy as np
root=Path(__file__).resolve().parent/'project'
run=root/'experiment_archive/2026-12-12/exp18-dynamics-bundle'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',ELOPE18_RESULT_DIR='rerun')
def call(stage,*args):
    subprocess.run([sys.executable,'-B',str(run/'code'/stage),*args],env=env,check=True)
call('selftest18.py')
if '--test-math' in sys.argv:sys.exit(0)
data=Path(env.get('ELOPE_DATA',root/'elope_dataset')).resolve()
if not (data/'train/0000.npz').exists():sys.exit('Supply ELOPE v1 files as described in README.')
env['ELOPE_DATA']=str(data)
call('data18.py')
for split in ('train','test'):
    call('long_view.py',split)
    call('refine18.py',split)
    call('predict18.py',split)
    with np.load(run/'rerun'/f'pred_{split}.npz') as f,np.load(run/'results'/f'pred_{split}.npz') as g:
        maximum=np.max(abs(f['multi']-g['multi']))
        print(split,'max component difference (m/s)',maximum)
        if maximum>1e-6:raise ValueError('Check Python and OpenCV builds before using these results.')
digest=hashlib.sha256((run/'rerun/multiscale_terrain.json').read_bytes()).hexdigest()
print('submission byte hash',digest)
if digest!='2113c5e174f1546b4a2fe2f14b8805ab0c583342172b548afa93032a6b1b5fb0':
    print('Numerical checks passed, but the byte-level fingerprint differs.')
