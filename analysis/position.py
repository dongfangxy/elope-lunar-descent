"""Fixed-length gaps in visual support at three positions, with matched counts."""
from controls import HERE, OUT, aligned, solve, combine, ProcessPoolExecutor, np
def task(pair):
    i,case=pair
    t,R,h=aligned(i,.1)
    with np.load(OUT/'refined_train.npz') as f:
        v=f[f'v{i}'];obs={s:f[f's{s}_{i}'] for s in (2,3,6)}
    fits=[]; counts=[]
    for rep in range(6):
        arms={}
        for s,q in obs.items():
            start=(1,(120-s-30)//2,119-s-30)[case]
            valid=(q[:,0]<start)|(q[:,0]>=start+30)
            if rep==0:
                keep=valid
                counts.append(int(valid.sum()))
            else:
                rng=np.random.default_rng(8110000+case*100000+rep*1000+10*i+s)
                keep=np.sort(rng.choice(len(q),int(valid.sum()),replace=False))
            arms[s]=solve(t,R,h,q[keep],v,s)
        fits.append(combine(arms))
    return np.stack(fits),counts
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        out=list(ex.map(task,[(i,j) for i in range(28) for j in range(3)]))
    np.savez_compressed(HERE/'positions.npz',velocity=np.stack([v for v,n in out]).reshape(28,3,6,120,3),
                        counts=np.array([n for v,n in out]).reshape(28,3,3))
    print('Three gap locations, each with five matched controls')
