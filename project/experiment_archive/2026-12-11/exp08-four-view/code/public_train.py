"""Train whitelist; decode only the attitude columns of the mixed trajectory member."""
import ast
import hashlib
import struct
import zipfile
from pathlib import Path
import numpy as np

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[2]
BASE=EXP.parent/'exp01-vertical-observation'/'results'/'train_pair.npz'
BASE_SHA='4d52e42174bc970dd5e12ecbfecbaf52ca2b0d2746907c69d01fdb6d6c9a585f'
PROTOCOL_SHA='bc454857bc5ccc6ef3bdb16bc6083ea061d64426256e5e7ed75b09285736d71a'
IDS=tuple(range(28))


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def array_sha(a):
    """Hash dtype.str + LF, shape as comma-separated integers + LF, then C-order bytes."""
    h=hashlib.sha256(); h.update((a.dtype.str+'\n'+','.join(map(str,a.shape))+'\n').encode('ascii'))
    h.update(memoryview(np.ascontiguousarray(a)).cast('B')); return h.hexdigest()


def train_path(i):
    if type(i) is not int or i not in IDS:
        raise ValueError('train ID out of whitelist')
    return ROOT/'elope_dataset'/'train'/f'{i:04d}.npz'


def exact_read(f,n):
    b=f.read(n)
    if len(b)!=n: raise ValueError('short NPY member')
    return b


def attitude_member(z):
    # ZIP inflation may traverse unselected bytes, but no numerical array or digest of
    # them exists here. Only the selected 3*120 scalar representations pass to NumPy.
    with z.open('traj.npy') as f:
        if exact_read(f,6)!=b'\x93NUMPY': raise ValueError('invalid NPY member')
        ver=tuple(exact_read(f,2))
        if ver not in ((1,0),(2,0),(3,0)): raise ValueError('unknown NPY version')
        sz=2 if ver==(1,0) else 4
        n=struct.unpack('<H' if sz==2 else '<I',exact_read(f,sz))[0]
        if n>65536: raise ValueError('implausible NPY header')
        hdr=ast.literal_eval(exact_read(f,n).decode('utf8' if ver==(3,0) else 'latin1'))
        typ=np.dtype(hdr['descr']); rows,cols=hdr['shape']; base=f.tell()
        if rows!=120 or cols<9 or typ.kind!='f': raise ValueError('invalid attitude matrix layout')
        item=typ.itemsize
        if hdr['fortran_order']:
            f.seek(base+6*rows*item); raw=exact_read(f,3*rows*item)
            return np.frombuffer(raw,typ).reshape(rows,3,order='F').copy(order='C')
        selected=bytearray(3*rows*item)
        for j in range(rows):
            f.seek(base+(j*cols+6)*item); selected[3*j*item:3*(j+1)*item]=exact_read(f,3*item)
        return np.frombuffer(selected,typ).reshape(rows,3).copy()


def public_inputs(i):
    path=train_path(i)
    with zipfile.ZipFile(path,'r') as z:
        att=attitude_member(z)
    with np.load(path,allow_pickle=False) as d:
        t=d['timestamps']; e=d['events']; rm=d['range_meter']
    if t.shape!=(120,) or rm.ndim!=2 or rm.shape[1]!=2 or not len(rm): raise ValueError('invalid public input shapes')
    if e.ndim!=1 or set(e.dtype.names or ())!={'t','x','y','p'}: raise ValueError('unexpected event fields')
    if not np.isfinite(t).all() or not np.all(np.diff(t)>0) or not np.all(np.diff(rm[:,0])>0):
        raise ValueError('invalid public timebase')
    if not np.isfinite(rm[:,0]).all() or np.any(e['t'][1:]<e['t'][:-1]): raise ValueError('invalid event/range timebase')
    digests={k:array_sha(v) for k,v in [('timestamps',t),('range_meter',rm),('traj[:,6:9]',att)]}
    for k in ('t','x','y','p'): digests['events.'+k]=array_sha(e[k])
    return t.astype('f8'),e,rm,att.astype('f8'),digests


def baseline():
    if file_sha(BASE)!=BASE_SHA: raise ValueError('baseline source SHA-256 mismatch')
    with np.load(BASE,allow_pickle=False) as d:
        ids=d['ids']; a=d['baseline']
    if not np.array_equal(ids,IDS) or a.shape!=(28,120,3) or a.dtype.kind!='f' or not np.isfinite(a).all():
        raise ValueError('invalid baseline layout')
    return ids,a
