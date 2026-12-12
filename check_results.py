"""Read-only verification of the published contrasts. Does not need the original data."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
a=Path(__file__).resolve().parent
sd=a/'analysis/source_data'
root=a/'project/experiment_archive/2026-12-12/exp18-dynamics-bundle/results'
def rows(name):
    with (sd/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
F=rows('count_locked_tracks.csv');assert len(F)==28*5*4
for j in range(0,len(F),4):
    block=F[j:j+4]
    assert len({tuple(r[k] for k in ('length','sequence','n2','n3','n6')) for r in block})==1
    assert [r['arm'] for r in block]==['Early','Middle','Late','Distributed']
f=np.load(sd/'support_curves.npz')
D=f['difference'];w=1000/f['heights'];assert D.shape==(5,28,3,120)
assert list(f['lengths'])==[10,20,30,40,50]
E=rows('count_locked_effects.csv')
idx=np.random.default_rng(20261212).integers(0,28,(20000,28))
for row in E:
    gap=D[int(row['length'])//10-1]
    z=gap*w[:,None] if row['metric']=='normalized' else gap
    parts=dict(Early=z[:,0],Middle=z[:,1],Late=z[:,2])
    diff=parts.get(row['location'],z[:,2]-z[:,0]).mean(1)
    lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
    np.testing.assert_allclose([lo,hi,diff.mean()],[float(row[k]) for k in ('low','high','mean')],atol=1e-12,rtol=0)
    assert sum(diff>0)==int(row['positive'])
r=D[2,:,2]-D[2,:,0]
v=r.mean(1);z=(r*w).mean(1)
baseline=v*w.mean(1)
cov=((r-v[:,None])*(w-w.mean(1)[:,None])).mean(1)
np.testing.assert_allclose(baseline+cov,z,atol=1e-12,rtol=0)
assert sum((v<0)&(z>0))==10 and sum((v>0)&(z<0))==1
assert np.all(v.sum()-v<0) and np.all(z.sum()-z>0)
print('Largest absolute contrasts, IDs:',abs(v).argmax(),abs(z).argmax())
print('Late minus early:',v.mean(),z.mean(),'constant weight:',baseline.mean(),'covariance:',cov.mean())
print('All 140 budget groups, 40 means and bootstrap intervals, 28 leave-one-out signs verified.')
assert hashlib.sha256((root/'multiscale_terrain.json').read_bytes()).hexdigest()=='2113c5e174f1546b4a2fe2f14b8805ab0c583342172b548afa93032a6b1b5fb0'
rec=json.loads((a/'result/receipt.json').read_bytes())
one,two=rec['leaderboard']['rows'][1:3]
assert rec['status']['scored'] and one[0]=='Chengxi Zhang' and two[0]=='Team HRI'
gain=100*(1-float(one[-1])/float(two[-1]))
assert round(gain,2)==25.33
print('Postmortem score',one[-1], 'relative reduction (%)',gain)
