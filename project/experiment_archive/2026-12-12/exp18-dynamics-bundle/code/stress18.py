"""Remove matches after the two common passes. Earlier estimates stay fixed."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from data18 import OUT, path, dump, csvout
from predict18 import SEED, solve, aligned


def stress(i):
    split = 'train' if i < 28 else 'test'
    with np.load(OUT / f'refined_{split}.npz') as f:
        v, p = f[f'v{i}'], f[f's3_{i}']
        rng = np.random.default_rng(SEED+i)
        rng.random(len(f[f's2_{i}']))  # align stride-3 masks with predict18
    t,R,h = aligned(i,.1)
    j = p[:,0]
    masks = {'half':rng.random(len(p))<.5, 'prefix50':j>=50,
             'middle30':(j+3<45)|(j>=75), 'tail15':j+3<105}
    outputs = {}
    for k, mask in masks.items():
        outputs[k] = {name:solve(t,R,h,p[mask],v,3,w,terrain)
                      for name,w,terrain in [('surface',.25,True),('plane',.3,False)]}
        if i>=28:
            break
    return outputs


def main():
    with ProcessPoolExecutor(4) as pool:
        all_rows = list(pool.map(stress,range(93)))
    tr = np.stack([np.load(path(i))['traj'][:,2:6] for i in range(28)])
    summary = {}
    ids = range(28,93)
    rows = [dict(id=i) for i in ids]
    proxy = np.stack([aligned(i,0)[2] for i in ids])
    with np.load(OUT/'pred_test.npz') as test, np.load(OUT/'pred_train.npz') as train:
        for name in ('multi','surface','plane'):
            scores = {}
            for k in all_rows[0]:
                v = train[k] if name=='multi' else np.stack([r[k][name] for r in all_rows[:28]])
                scores[k] = float(np.mean(np.linalg.norm(v-tr[:,:,1:],axis=2)/abs(tr[:,:,0])))
            v = test['half'] if name=='multi' else np.stack([r['half'][name] for r in all_rows[28:]])
            d = (np.linalg.norm(v-test[name],axis=2)/proxy).mean(1)
            for row,value in zip(rows,d):
                row[name] = float(value)
            summary[name] = dict(train=scores, test_change_after_half=dict(mean=float(d.mean()),
                median=float(np.median(d)), max=float(d.max()), worst=int(28+d.argmax())))
    dump(OUT/'stress.json',summary)
    csvout(OUT/'sensitivity.csv',rows)
    print(summary)


if __name__=='__main__':
    main()
