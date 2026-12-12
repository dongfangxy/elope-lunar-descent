"""Image observations shared by fitting and label-free audits."""
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[2]
OLD = ROOT / 'experiment_archive/2026-12-11'
PREV = OLD / 'exp17-three-candidates/results'
OUT = EXP / os.environ.get('ELOPE18_RESULT_DIR', 'results')
if not OUT.resolve().is_relative_to(EXP) or OUT.resolve() == EXP:
    raise ValueError('Results must stay in a subdirectory of this experiment')
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(OLD / 'exp14-batch-bundle/code'))
from base14 import rot, unitz, SP, DE, paired, csvout, dump, load, sha
from public_train import attitude_member
from matches import link, view


def path(i):
    return Path(os.environ.get('ELOPE_DATA', ROOT / 'elope_dataset')) / ('train' if i < 28 else 'test') / f'{i:04d}.npz'


def inputs(i):
    with zipfile.ZipFile(path(i)) as z:
        R = np.stack([rot(a) for a in attitude_member(z)])
    with np.load(path(i), allow_pickle=False) as f:
        t, rm = f['timestamps'].astype(float), f['range_meter']
    h = np.interp(t, rm[:, 0], rm[:, 1]) * R[:, 2, 2]
    assert np.all(h > 0) and len(t) == 120 and np.all(np.diff(t) > 0)
    return t - t[0], R, h


def observe(i, events=None):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with np.load(path(i), allow_pickle=False) as f:
        t = f['timestamps'].astype(float)
        e = f['events'] if events is None else events
    lo, hi = np.searchsorted(np.ascontiguousarray(e['t']),
                             np.ceil((t + np.array([[-.08], [.08]])) * 1e6).astype('i8'))
    points = []
    for j in range(len(t)-1):
        if min(hi[j:j+2]-lo[j:j+2]) < 160:
            continue
        p, q, fb, corr = link(view(e, lo[j], hi[j]), view(e, lo[j+1], hi[j+1]))
        if len(p):
            points.append(np.column_stack((np.full(len(p), j), p, q, fb, corr)))
    return np.vstack(points) if points else np.empty((0, 7))


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        pts = dict(zip(map(str, range(93)), pool.map(observe, range(93))))
    np.savez_compressed(OUT / 'matches.npz', **pts)
    print('points', sum(map(len, pts.values())))
