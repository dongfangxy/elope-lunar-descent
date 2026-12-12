"""Shared paths and preregistered constants. All paths relative to the local project."""
import csv, hashlib, json, sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
EXP=Path(__file__).resolve().parents[1]; DAY=EXP.parent; ROOT=DAY.parents[1]
OUT=EXP/'results'; AUX=DAY/'exp08-four-view'/'code'
IDS=tuple(range(28)); SPARSE=(4,9,18,19,22,25); DENSE=tuple(i for i in IDS if i not in SPARSE)
DISC=tuple(sorted(DENSE[::2]+SPARSE[::2])); CONF=tuple(i for i in IDS if i not in DISC)
GRID=np.arange(-120,121,10,dtype=int); Z=12; K=59; F=241.4; C=99.5
SEED=20261211; NBOOT=20000

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def bj(): return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def rel(p): return p.relative_to(ROOT).as_posix()
def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+chr(10),encoding='utf-8')
def load(p): return json.loads(p.read_bytes())
def csvout(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def paired(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);assert a.shape==b.shape
    if not len(a):return dict(n=0,zero=None,alternative=None,delta=None,ci95=[None,None],wins=0,ties=0,losses=0,drop_best_delta=None)
    d=b-a;ix=np.random.default_rng(SEED).integers(len(d),size=(NBOOT,len(d)));ci=np.quantile(d[ix].mean(1),[.025,.975]);return dict(n=len(d),zero=float(a.mean()),alternative=float(b.mean()),delta=float(d.mean()),ci95=ci.tolist(),wins=int((d<0).sum()),ties=int((d==0).sum()),losses=int((d>0).sum()),drop_best_delta=float(np.delete(d,np.argmin(d)).mean()) if len(d)>1 else None)
def select(curve):
    assert np.isfinite(curve).all(); jj=np.flatnonzero(curve<=curve.min()+1e-10);return int(min(jj,key=lambda j:(abs(int(GRID[j])),int(GRID[j]))))
def verify_files(fp):
    for name,h in fp.items():
        if sha(ROOT/name)!=h: raise ValueError('digest mismatch: '+name)
def library():
    if str(AUX) not in sys.path:sys.path.append(str(AUX))
