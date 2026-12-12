"""Score per descent, then resample whole paired descents. No frame-level tests."""
from controls import *
from data18 import SP, DE, inputs, OLD
import csv,json
from scipy.stats import spearmanr
sd=HERE/'source_data'
sd.mkdir(exist_ok=True)
def get(name):
    with np.load(name) as f:return {k:f[k] for k in f.files}
truth=np.stack([np.load(path(i))['traj'][:,2:6] for i in range(28)])
h=abs(truth[:,:,0])
y=truth[:,:,1:]
def errors(v):
    return np.linalg.norm(v-y,axis=2)/h
def pair(a,b):
    diff=b-a
    draws=np.random.default_rng(20261212).integers(0,len(diff),(20000,len(diff)))
    low,high=np.quantile(diff[draws].mean(1),[.025,.975])
    return dict(change=float(diff.mean()),low=float(low),high=float(high),better=int(sum(diff<0)),worse=int(sum(diff>0)),
                drop_largest_gain=float(np.delete(diff,np.argmin(diff)).mean()))
m=get(HERE/'matched.npz')
full=m['full']
base=np.load(OLD/'exp01-vertical-observation/results/train_pair.npz')['baseline']
old=np.load(OLD/'exp17-three-candidates/results/A_3d_full.npz')['alternative']
pred=get(OUT/'pred_train.npz')
with np.load(OUT/'long_train.npz') as stage:
    pred['adjacent']=np.stack([stage[f'v{i}'] for i in range(28)])
scat=get(HERE/'equal_count.npz')
e={k:errors(v) for k,v in m.items()}
e.update({k:errors(pred[k]) for k in ['adjacent','pass1','short','long','half','prefix50','middle30','tail15']})
e.update(base=errors(base),gated=errors(old))
e['scattered']=np.mean([errors(scat['scatter'][:,j]) for j in range(5)],axis=0)
thin=[]
for r in range(5):
    n=HERE/f'thin{r}.npz'
    if n.exists():
        v=get(n)
        thin.append(np.stack([errors(v['multi']),errors(v['surface'])]))
if len(thin)==5:
    e['thin'],e['thin3']=np.mean(thin,axis=0)
    if __name__=='__main__':csvout(sd/'thinning.csv',[dict(repeat=r,sequence=i,seed=20261212+r*1000+i,combined=thin[r][0,i].mean(),single3=thin[r][1,i].mean()) for r in range(5) for i in range(28)])
if __name__=='__main__':
    print('thin replicates',len(thin))
    stats=[]
    for k,v in e.items():
        d=pair(e['full'].mean(1),v.mean(1))
        stats.append(dict(arm=k,mean=v.mean(),median=np.median(v.mean(1)),early=v[:,:50].mean(),tail=v[:,-30:].mean(),dense=v[list(DE)].mean(),sparse=v[list(SP)].mean(),**d))
        print(k,*np.round(np.array([v.mean(),v[:,:50].mean(),v[:,-30:].mean(),d['change'],d['low'],d['high']])*1e3,5),d['better'],d['worse'])
    csvout(sd/'comparisons.csv',stats)
    csvout(sd/'trajectories.csv',[dict(sequence=i,sparse=int(i in SP),**{k:v[i].mean() for k,v in e.items()}) for i in range(28)])
    csvout(sd/'support.csv',[dict(sequence=i,stride=s,available=n,retained=q) for i in range(28) for s,(n,q) in zip((2,3,6),scat['counts'][i])])
    extra={}
    for a,b in [('base','full'),('gated','full'),('scattered','prefix50'),('no_depth','full'),('adjacent','pass1'),('pass1','full'),('single3','full')]+([('thin3','thin')] if len(thin)==5 else []):
        extra[a+' to '+b]=pair(e[a].mean(1),e[b].mean(1))
    print('paired',extra)
    f=np.linalg.norm(full-y,axis=2)
    extra.update(mps_full=float(f.mean()),mps_base=float(np.linalg.norm(base-y,axis=2).mean()),
        retained=float(scat['counts'][:,:,1].sum()/scat['counts'][:,:,0].sum()),
        worst=int(e['full'].mean(1).argmax()),end_share=float(e['full'][:,-30:].sum()/e['full'].sum()),
        mps_by_axis=np.mean(abs(full-y),axis=(0,1)).tolist(),std=float(e['full'].mean(1).std(ddof=1)))
    for name in ['full','base','gated']:
        print(name,np.argsort(e[name].mean(1)), np.quantile(e[name].mean(1),[0,.25,.5,.75,1]))
    if len(thin)==5:extra['thin_rep_scores']=[float(t[0].mean()) for t in thin]
    print('misc',list(extra.items())[-9:])
    dump(sd/'statistics.json',extra)
    csvout(sd/'time_series.csv',[dict(sequence=i,sample=j,seconds=t[j],height=h[i,j],
                **{k:e[k][i,j] for k in ['base','full','gated','scattered','prefix50']},
                **{k+axis:ar[i,j,c] for k,ar in [('ref_',y),('base_',base),('fit_',full)] for c,axis in enumerate('xyz')})
                for i in range(28) for t in [inputs(i)[0]] for j in range(120)])
