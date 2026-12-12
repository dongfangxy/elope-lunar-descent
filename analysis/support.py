"""Equal-count controls on the same precomputed visual correspondences."""
from controls import HERE, OUT, aligned, solve, combine, ProcessPoolExecutor, np
def scattered(i):
    t,R,h=aligned(i,.1)
    with np.load(OUT/'refined_train.npz') as f:
        v=f[f'v{i}'];obs={s:f[f's{s}_{i}'] for s in (2,3,6)}
    rows=[]
    for seed in range(5):
        arms={}
        for s,q in obs.items():
            n=int(np.sum(q[:,0]>=50))
            # Uniform without replacement, with full alignment and ordering retained.
            rng=np.random.default_rng(734100+seed*1000+10*i+s)
            indices=np.sort(rng.choice(len(q),size=n,replace=False))
            arms[s]=solve(t,R,h,q[indices],v,s)
        rows.append(combine(arms))
    return np.stack(rows),np.array([[len(q),int((q[:,0]>=50).sum())] for q in obs.values()])
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        data=list(ex.map(scattered,range(28)))
    np.savez_compressed(HERE/'equal_count.npz',scatter=np.stack([a for a,b in data]),counts=np.stack([b for a,b in data]))
    print('Finished equal-count controls')
