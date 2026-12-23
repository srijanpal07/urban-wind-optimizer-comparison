"""Uncompressed float16 copy of the 60 training/validation files, spin-up removed."""
import os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split450 import *

def one(j):
    c, a = j; out = f'{CACHE}/{c}_raw'; os.makedirs(out, exist_ok=True)
    b = f'{out}/' + os.path.basename(npz(c, a))[:-4]
    if os.path.exists(b + '.v.npy'): return f'skip {c} {a}'
    d = np.load(npz(c, a)); assert abs(float(d['angle']) - a) < 1e-3 and abs(float(d['speed']) - 2) < 1e-3
    for k in 'uv':
        x = d[k]; assert x.shape == (12500, 300, 300), x.shape
        x = x[FIRST_FRAME:].astype(np.float16); assert np.isfinite(x).all() and np.abs(x).max() < 12
        np.save(b + f'.{k}.tmp.npy', x); os.replace(b + f'.{k}.tmp.npy', b + f'.{k}.npy')
    return f'done {c} {a} {x.shape}'

if __name__ == '__main__':
    for c in SPLIT:
        os.makedirs(f'{CACHE}/{c}', exist_ok=True)
        np.save(f'{CACHE}/{c}/obstacle_mask_z2000.npy', np.load(f'{SRC}/{c}/obstacle_mask_z2000.npy'))
    with Pool(4) as p:
        for m in p.imap_unordered(one, [(c, a) for c, s in SPLIT.items() for a in s['train'] + s['val']]): print(m, flush=True)
    print('CACHE DONE')
