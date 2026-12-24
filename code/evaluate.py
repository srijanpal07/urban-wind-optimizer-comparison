"""Wind error (RMSE, m/s) of trained models on the unseen test city.

30 wind directions x 8 flights, mean of 20 samples x 20 ODE steps, scored against
the next 10 frames of the simulation. Flights are built once and stored, so every
run sees identical flights and identical noise.

evaluate.py build                     build the flight file (once)
evaluate.py score run [run ...]       score results/runs/<run>/final.pth
evaluate.py score --ckpt NAME=PATH    score any checkpoint
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(HERE, 'windfm'), os.path.join(HERE, 'windfm', 'scripts')]
if not os.path.isdir(os.path.join(HERE, 'windfm')):
    sys.exit('The wind model is unpublished and not included. See "What is not included" in README.md.')
import numpy as np
import torch
from split450 import SRC, CACHE, FIRST_FRAME, TEST_ANGLES, npz

SEEDS = [0, 2, 4, 6, 9, 11, 13, 15]
L_WIN, NFR, F6 = 1500, 12500, os.environ.get('WIND_REF_MODEL', '')
FLIGHTS, DB = f'{CACHE}/test_flights', f'{ROOT}/configs/db/db_demo_450_n6.npz'


def regions():
    from src.data.geometry import city_box
    solid = np.load(f'{SRC}/demo_city_450/obstacle_mask_z2000.npy').astype(bool)
    r0, r1, c0, c1 = city_box(solid); box = np.zeros_like(solid); box[r0:r1, c0:c1] = True
    return solid, dict(domain=~solid, box=box & ~solid)


def rmse(p, gt, m):
    return float(np.sqrt(((p[:, None] - gt) ** 2).sum(0)[:, m].mean()))


def build(ang):
    import calibrate_fm
    from bc_lookup import BCLookup
    from enoi import base_from_checkpoint
    torch.set_num_threads(1)
    ck = torch.load(F6, map_location='cpu', weights_only=False); solid, reg = regions(); H, W = solid.shape
    lk = BCLookup(DB, obstacle_mask=solid); src = base_from_checkpoint(ck, DB, solid, lookup=lk)
    d = np.load(npz('demo_city_450', ang, 'test'))
    u, v = (np.ascontiguousarray(d[k][FIRST_FRAME:]) for k in 'uv')
    ends = np.linspace(FIRST_FRAME + L_WIN + 1, NFR, 16).astype(int); out = []
    for s in SEEDS:
        E = ends[s] - FIRST_FRAME; S = E - L_WIN
        o, m, _, gt0, raw, w = calibrate_fm.build_obs_tensor(
            u[S:E], v[S:E], solid, H, W, np.random.default_rng(s), 'cpu', 1, return_obs_raw=True, return_weights=True,
            obs_channels=ck['obs_channels'], geo_rays=False, lbm_to_ms=ck['lbm_to_ms'], default_margin=ck['default_margin'],
            use_physical_kinematics=True, cell_size_m=1.5, dt_cfd=0.2, drone_speed_ms=3.0, flight_start_min_s=None,
            flight_min_s=220., flight_max_s=260., drone_hz=10., routing='intersection', prev_leg_weight=0.3,
            wind_mode='random', obs_halflife=600., gt_frames=10, no_coord_ramps=True,
            obs_base=ck['obs_base_channels'], bc_cond='full', bc_lookup=src)
        assert raw['t'].min() > 0
        t = S + int(round(float(raw['t'].max())))
        gt = np.stack([u[t:t + 10], v[t:t + 10]]).astype(np.float32)
        if gt.shape[1] < 10: gt = np.concatenate([gt, np.repeat(gt[:, -1:], 10 - gt.shape[1], 1)], 1)
        L = np.stack(lk.predict_from_obs(raw, sample_weights=w)[:2]); N = np.stack(src.predict_from_obs(raw, sample_weights=w)[:2])
        out.append(dict(obs=o[0].numpy(), geo=m[0].numpy(), gt=gt, angle=ang, seed=s,
                        base=[rmse(L, gt, reg['box']), rmse(L, gt, reg['domain']), rmse(N, gt, reg['box']), rmse(N, gt, reg['domain'])]))
    np.savez(f'{FLIGHTS}/a{ang:03d}.npz', **{k: np.stack([x[k] for x in out]) for k in out[0]})
    return ang


def score(name, path, outdir, angles, bs):
    from src.models.loader import build_model
    solid, reg = regions(); S = torch.from_numpy(~solid).float().cuda()
    model, _, _ = build_model({**torch.load(path, map_location='cpu', weights_only=False)}, 'cuda')
    rows, fields, t0 = [], {}, time.time()
    for a in angles:
        f = np.load(f'{FLIGHTS}/a{a:03d}.npz')
        for i, s in enumerate(f['seed']):
            o, g = (torch.from_numpy(f[k][i:i + 1]).cuda() for k in ('obs', 'geo'))
            torch.manual_seed(int(s))
            z = torch.cat([torch.randn(1, 2, 1, *solid.shape, device='cuda') for _ in range(20)])
            with torch.no_grad():
                for j in range(0, 20, bs):
                    x = z[j:j + bs]; n = len(x)
                    for k in range(20):
                        with torch.amp.autocast('cuda'):
                            vel = model(x, torch.full((n,), k / 20, device='cuda'), o.expand(n, -1, -1, -1), g.expand(n, -1, -1, -1))
                        x = (x + vel.float() / 20) * S
                    z[j:j + bs] = x
            p = z.mean(0)[:, 0].cpu().numpy(); gt = f['gt'][i]
            rows.append(dict(angle=a, seed=int(s), box=rmse(p, gt, reg['box']), domain=rmse(p, gt, reg['domain']),
                             lookup_box=float(f['base'][i][0]), enoi_box=float(f['base'][i][2]),
                             lookup_domain=float(f['base'][i][1]), enoi_domain=float(f['base'][i][3])))
            if i == 0: fields[f'a{a:03d}'] = p.astype(np.float16)
    r = {k: float(np.mean([q[k] for q in rows])) for k in rows[0] if k not in ('angle', 'seed')}
    json.dump({**r, 'per_flight': rows}, open(f'{outdir}/test.json', 'w')); np.savez_compressed(f'{outdir}/test_fields.npz', **fields)
    print(f'{name:28s} box {r["box"]:.4f} domain {r["domain"]:.4f} | lookup box {r["lookup_box"]:.4f} EnOI box {r["enoi_box"]:.4f}  ({time.time()-t0:.0f}s, {len(rows)} flights)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['build', 'score']); ap.add_argument('runs', nargs='*')
    ap.add_argument('--ckpt'); ap.add_argument('--runs-dir', default='results/runs'); ap.add_argument('--angles', type=int, nargs='+', default=TEST_ANGLES); ap.add_argument('--bs', type=int, default=20)
    a = ap.parse_intermixed_args()
    if a.cmd == 'build':
        os.makedirs(FLIGHTS, exist_ok=True)
        with ProcessPoolExecutor(4) as ex:
            for x in ex.map(build, [q for q in a.angles if not os.path.exists(f'{FLIGHTS}/a{q:03d}.npz')]): print('built', x, flush=True)
    elif a.ckpt:
        n, p = a.ckpt.split('=', 1); d = f'{ROOT}/results/reference/{n}'; os.makedirs(d, exist_ok=True); score(n, p, d, a.angles, a.bs)
    else:
        for n in a.runs:
            d = f'{ROOT}/{a.runs_dir}/{n}'
            if not os.path.exists(f'{d}/test.json') and os.path.exists(f'{d}/final.pth'): score(n, f'{d}/final.pth', d, a.angles, a.bs)
