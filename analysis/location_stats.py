from summary import *
data=get(HERE/'positions.npz')
v=data['velocity']
series=np.linalg.norm(v-y[:,None,None,:,:],axis=-1)/h[:,None,None,:]
rows=[]
for k,region in enumerate(('early','central','late')):
    scattered=series[:,k,1:].mean(1)
    gap=series[:,k,0]
    for i in range(28):
        rows.append(dict(location=region,sequence=i,n2=data['counts'][i,k,0],n3=data['counts'][i,k,1],
                         n6=data['counts'][i,k,2],distributed=scattered[i].mean(),gap=gap[i].mean()))
    print(region,scattered.mean(),gap.mean(),pair(scattered.mean(1),gap.mean(1)))
    print('m/s',region,(scattered*h).mean(),(gap*h).mean(),pair((scattered*h).mean(1),(gap*h).mean(1)))
csvout(sd/'position.csv',rows)
cost=series[:,:,0]-series[:,:,1:].mean(2)
rv=cost*h[:,None,:]
effects={}
for unit,loss in [('normalized',cost),('mps',rv)]:
    avg=loss.mean(2)
    effects[unit]={name:pair(np.zeros(28),avg[:,k]) for k,name in enumerate(('early','central','late'))}
    effects[unit]['late_minus_early']=pair(avg[:,0],avg[:,2])
    print(unit,effects[unit]['late_minus_early'])
dump(sd/'positions_stats.json',effects)
weights=1/h
constant=rv.mean(2)*weights.mean(1)[:,None]
covar=((rv-rv.mean(2,keepdims=True))*(weights-weights.mean(1)[:,None])[:,None,:]).mean(2)
np.testing.assert_allclose(constant+covar,cost.mean(2),rtol=0,atol=1e-16)
csvout(sd/'weighting.csv',[dict(sequence=i,location=region,mean_weight=weights[i].mean(),constant=constant[i,k],covariance=covar[i,k],penalty=cost[i,k].mean()) for k,region in enumerate(('early','central','late')) for i in range(28)])
print('Decomposition',constant.mean(0)*1e3,covar.mean(0)*1e3, pair(constant[:,0],constant[:,2]),pair(covar[:,0],covar[:,2]))
csvout(sd/'position_effects.csv',[dict(sequence=i,location=region,matched_count=int(data['counts'][i,k].sum()),normalized=cost[i,k].mean(),mps=rv[i,k].mean()) for k,region in enumerate(('early','central','late')) for i in range(28)])
csvout(sd/'position_time.csv',[dict(location=lbl,frame=j,distributed=series[:,k,1:,j].mean(),gap=series[:,k,0,j].mean()) for k,lbl in enumerate(('early','central','late')) for j in range(120)])
test=get(OUT/'pred_test.npz')
print('peak mean',e['prefix50'].mean(0).max())
print('duration',np.ptp([inputs(i)[0][-1] for i in range(28)]),min(inputs(i)[0][-1] for i in range(28)),max(inputs(i)[0][-1] for i in range(28)))
print('error trajectory',[(i,round(e['full'][i].mean()*1e3,3),round(e['base'][i].mean()*1e3,3)) for i in (7,9,19,25)])
print('start,end',h[:,0].min(),h[:,0].max(),h[:,-1].min(),h[:,-1].max())
print('score relative',100*(1-e['full'].mean()/e['no_depth'].mean()),100*(1-e['full'][:,-30:].mean()/e['no_depth'][:,-30:].mean()),100*(e['prefix50'].mean()/e['scattered'].mean()-1))
print('events duration mins',np.quantile([inputs(i)[0][-1] for i in range(93)],[0,1]))
with np.load(OUT/'matches.npz') as ma,np.load(OUT/'refined_test.npz') as te,np.load(OUT/'refined_train.npz') as tr:
    rows=[]
    for i in range(93):
        d=tr if i<28 else te
        a=ma[str(i)]; b=d[f's3_{i}']
        rows.append(dict(id=i,adj_pairs=len(np.unique(a[:,0])),revised_pairs=len(np.unique(b[:,0])),adj_points=len(a),revised_points=len(b)))
    csvout(sd/'coverage.csv',rows)
    print('coverage',[(k,np.median([r[k] for r in rows if r['id']>=28])) for k in list(rows[0])[1:]])
    print([x for x in rows if x['id'] in [7,9,19,41,54,69]])
with (OUT/'sensitivity.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
print('sensitivity',pair(np.array([float(r['surface']) for r in rows]),np.array([float(r['multi']) for r in rows])))
