import csv,hashlib,json,sys
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
EXP=Path(__file__).resolve().parents[1];DAY=EXP.parent;ROOT=DAY.parents[1];OUT=EXP/'results'
P11=DAY/'exp11-event-attitude-clock';P12=DAY/'exp12-sparse-event-budget';P08=DAY/'exp08-four-view';P01=DAY/'exp01-vertical-observation'
BASE=P01/'results'/'train_pair.npz';BASHA='4d52e42174bc970dd5e12ecbfecbaf52ca2b0d2746907c69d01fdb6d6c9a585f'
IDS=tuple(range(28));SP=(4,9,18,19,22,25);DE=tuple(i for i in IDS if i not in SP)
DISC=(0,2,4,5,7,10,12,14,16,18,20,22,23,26);CONF=tuple(i for i in IDS if i not in DISC)
F,C,N=241.4,99.5,200;HALF=.08;SEED=20261211;NBOOT=20000
for extra in (P11/'code',P08/'code'):sys.path.insert(0,str(extra))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rel(p):return p.relative_to(ROOT).as_posix()
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def load(p):return json.loads(p.read_bytes())
def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+chr(10),encoding='utf8')
def csvout(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(paths):return {rel(p):sha(p) for p in paths}
def check(h):
    for n,v in h.items():
        if sha(ROOT/n)!=v:raise ValueError('digest mismatch: '+n)
def paired(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);assert a.shape==b.shape
    if not len(a):return dict(n=0,reference=None,alternative=None,delta=None,ci=[None,None],wins=0,ties=0,losses=0,drop_best=None)
    dd=b-a;ix=np.random.default_rng(SEED).integers(len(dd),size=(NBOOT,len(dd)))
    return dict(n=len(dd),reference=float(a.mean()),alternative=float(b.mean()),delta=float(dd.mean()),ci=np.percentile(dd[ix].mean(1),[2.5,97.5]).tolist(),wins=int((dd<0).sum()),ties=int((dd==0).sum()),losses=int((dd>0).sum()),drop_best=float(np.delete(dd,np.argmin(dd)).mean()) if len(dd)>1 else None)
def ledger():
    with (ROOT/'experiment_archive/ledger.csv').open(encoding='utf-8-sig',newline='') as f:r=list(csv.DictReader(f))
    n=[x for x in r if x['class']!='experiment']
    return dict(nonexperiment=len(n),platform=sum(x['class']=='submission_event' for x in n),experiments=len(r)-len(n),nonexperiment_sha256=hashlib.sha256(json.dumps(n,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest())
def rot(a):
    p,t,s=a;cp,sp=np.cos(p),np.sin(p);ct,st=np.cos(t),np.sin(t);cs,ss=np.cos(s),np.sin(s)
    return np.array([[cs*ct,cs*st*sp-ss*cp,cs*st*cp+ss*sp],[ss*ct,ss*st*sp+cs*cp,ss*st*cp-cs*sp],[-st,ct*sp,ct*cp]])
def unitz(p,R):
    r=np.column_stack(((p-C)/F,np.ones(len(p))))
    w=np.einsum('nij,nj->ni',R,r) if np.ndim(R)==3 else r@R.T
    assert np.all(w[:,2]>.1);return w[:,:2]/w[:,2,None]
def pixels(q,R):
    u=np.column_stack((q,np.ones(len(q))))
    v=np.einsum('nji,nj->ni',R,u) if np.ndim(R)==3 else u@R
    assert np.all(v[:,2]>.1);return C+F*v[:,:2]/v[:,2,None]
