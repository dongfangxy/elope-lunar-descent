"""Thin raw training events before all new image stages. Keep legacy priors fixed."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from data18 import OUT, inputs, observe, path, csvout, dump, SP, DE
from long_view import prior_all, frames, correspond
from predict18 import aligned, solve, combine, SEED
from solver import fit


def run(i):
    t,R,h = inputs(i)
    with np.load(path(i)) as f:
        raw = f['events']
        events = raw[np.random.default_rng(SEED+i).random(len(raw)) < .20]
    p = observe(i, events)
    v, _ = fit(t,R,h,p,prior_all()[i],burn=1.,parallel=.5)
    fr = frames(t,R,h,v,i,events=events)
    q = correspond(fr,t,R,h,v,3)
    t,R,h = aligned(i,.10)
    # The original refine stage fits even if correspondences are empty.
    v,_ = fit(t,R,h,q,v,parallel=.3,noise=.12,burn=.25,tv=1.,stride=3,slope=.02)
    fr = frames(t,R,h,v,i,second_order=True,events=events)
    obs = {s:correspond(fr,t,R,h,v,s) for s in (2,3,6)}
    arms = {s:solve(t,R,h,obs[s],v,s) for s in obs}
    plane = solve(t,R,h,obs[3],v,3,.3,False)
    return dict(id=i, events=len(raw), kept=len(events), adjacent=len(p), stride3=len(obs[3])), {
        'surface':arms[3], 'plane':plane, 'multi':combine(arms)}


def main():
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(run,range(28)))
    preds = {name:np.stack([r[1][name] for r in results]) for name in results[0][1]}
    np.savez_compressed(OUT/'thinned.npz',**preds)
    truth = np.stack([np.load(path(i))['traj'][:,2:6] for i in range(28)])
    scores = {name:(np.linalg.norm(v-truth[:,:,1:],axis=2)/abs(truth[:,:,0])).mean(1)
              for name,v in preds.items()}
    summary = {name:dict(all=float(e.mean()), dense=float(e[list(DE)].mean()),
                         sparse=float(e[list(SP)].mean()),worst=int(e.argmax()),maximum=float(e.max()))
               for name,e in scores.items()}
    csvout(OUT/'thinned.csv',[dict(row,**{name:float(e[i]) for name,e in scores.items()})
                             for i,(row,_) in enumerate(results)])
    dump(OUT/'thinning.json',dict(seed_plus_id=SEED, probability=.2,legacy_prior='fixed',scores=summary))
    print(summary)


if __name__ == '__main__':
    main()
