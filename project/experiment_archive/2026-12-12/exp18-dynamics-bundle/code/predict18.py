"""Use identical estimators on the train and test splits. No label access."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys

import numpy as np

from data18 import OUT, sha, dump
from refine18 import aligned
from solver import fit
from terrain import local_depth

FILES = {'multi': 'multiscale_terrain.json', 'surface': 'terrain_stride3.json',
         'plane': 'local_plane_stride3.json'}
STRIDES = (2, 3, 6)
OFFSETS = (0., .05, .10, .15, .20)
SEED = 20261212


def solve(t, R, h, points, prior, stride, weight=.25, terrain=True):
    if not len(points):
        return prior.copy()
    dep = local_depth(t, R, h, points, prior) if terrain else None
    v, _ = fit(t, R, h, points, prior, stride=stride, parallel=weight,
               noise=.12, burn=.25, tv=1., slope=.02, depth=dep)
    if v.shape != (120, 3) or not np.isfinite(v).all():
        raise ValueError('Invalid solver output')
    return v


def combine(arms):
    return (arms[2] + 2*arms[3] + arms[6])/4


def estimate(i):
    split = 'train' if i < 28 else 'test'
    with np.load(OUT / f'refined_{split}.npz') as f:
        prior = f[f'v{i}']
        obs = {s: f[f's{s}_{i}'] for s in STRIDES}
    t, R, h = aligned(i, .1)
    arms = {s: solve(t, R, h, obs[s], prior, s) for s in STRIDES}
    pred = {'multi': combine(arms), 'surface': arms[3],
            'plane': solve(t,R,h,obs[3],prior,3,.3,False),
            'short': arms[2], 'long': arms[6], 'pass1': prior}
    # A fixed earlier prior and motion-compensated frames are held constant.
    # These are stress tests of final-stage support, not raw event outages.
    rng = np.random.default_rng(SEED + i)
    for key in ('half', 'prefix50', 'middle30', 'tail15'):
        variants = {}
        for s, p in obs.items():
            j = p[:,0]
            if key == 'half':
                keep = rng.random(len(p)) < .5
            elif key == 'prefix50':
                keep = j >= 50
            elif key == 'middle30':
                keep = (j+s < 45) | (j >= 75)
            else:
                keep = j+s < 105
            variants[s] = solve(t,R,h,p[keep],prior,s)
        pred[key] = combine(variants)
        if split == 'test':
            break
    if split == 'train':
        # Final-stage sensitivity. Earlier components were developed on these tracks.
        for d in OFFSETS:
            _, _, height = aligned(i,d)
            for w in (.15,.25,.5):
                key = f'grid_{d:.2f}_{w:.2f}'
                pred[key] = solve(t, R, height, obs[3], prior, 3, w)
    return pred


def export(pred):
    for name, filename in FILES.items():
        obj = {str(i+28): {axis: v[:,k].tolist() for k,axis in enumerate(('vx','vy','vz'))}
               for i,v in enumerate(pred[name])}
        (OUT / filename).write_bytes(json.dumps(obj, allow_nan=False, separators=(',',':')).encode())


if __name__ == '__main__':
    split = sys.argv[1]
    ids = {'train':range(28), 'test':range(28,93)}[split]
    with ProcessPoolExecutor(4) as pool:
        all_rows = list(pool.map(estimate, ids))
    result = {k:np.stack([row[k] for row in all_rows]) for k in all_rows[0]}
    target = OUT / f'pred_{split}.npz'
    np.savez_compressed(target, **result)
    if split == 'test':
        export(result)
    dump(OUT / f'seal_{split}.json', {f.name:sha(f) for f in
         [target, OUT/'matches.npz', OUT/f'long_{split}.npz', OUT/f'refined_{split}.npz']})
    print(split, len(ids), sha(target))
