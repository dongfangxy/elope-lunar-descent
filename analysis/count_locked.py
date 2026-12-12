"""Match the number of correspondences across every location within each track and stride."""
from controls import HERE, OUT, aligned, solve, combine, ProcessPoolExecutor, np
from pathlib import Path
LENGTHS=(10,20,30,40,50)
def task(args):
    i,L=args
    t,R,h=aligned(i,.1)
    with np.load(OUT/'refined_train.npz') as f:
        v=f[f'v{i}'];obs={s:f[f's{s}_{i}'] for s in (2,3,6)}
    arms={};counts=[]
    for s,q in obs.items():
        starts=(1,(120-s-L)//2,119-s-L)
        valid=[np.flatnonzero((q[:,0]<a)|(q[:,0]>=a+L)) for a in starts]+[np.arange(len(q))]
        n=min(map(len,valid));counts.append([len(q),n])
        if not n:raise ValueError((i,L,s))
        for c,pool in enumerate(valid):
            for rep in range(5):
                seed=2026121200+L*100000+10000*c+1000*rep+10*i+s
                keep=np.sort(np.random.default_rng(seed).choice(pool,size=n,replace=False))
                arms.setdefault((rep,c),{})[s]=solve(t,R,h,q[keep],v,s)
    return np.array([[combine(arms[r,c]) for c in range(4)] for r in range(5)]),counts
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        for L in (30,10,50,20,40):
            out=list(ex.map(task,[(i,L) for i in range(28)]))
            np.savez_compressed(HERE/f'locked_{L}.npz',velocity=np.stack([v for v,n in out]),counts=np.array([n for v,n in out]))
            print('Finished',L,flush=True)
