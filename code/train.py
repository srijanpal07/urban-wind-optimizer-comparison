"""Train the wind model with one optimizer and one set of settings.

The model, data and loss are the same for every run. Length is counted in optimizer
steps, examples are shuffled across cities and wind directions, and validation uses
fixed noise and flow times, so its value is reproducible.
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, 'windfm'), os.path.join(HERE, 'windfm', 'scripts')]
if not os.path.isdir(os.path.join(HERE, 'windfm')):
    sys.exit('The wind model is unpublished and not included. See "What is not included" in README.md.')
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import optimizers
from src.data.drone_sampler import DroneSampler
from src.models.flow_matching import FlowMatchingModel
import src.training.train_fm as research
from src.training.train_fm import WindSequenceDataset
from bc_lookup import COND_CHANNELS
from split450 import SPLIT, CACHE, npz

ROOT = os.path.dirname(HERE)
PROTO = dict(T_out=1, obs_window=30, obs_channels=7, wind_mode='random',
             use_physical_kinematics=True, cell_size_m=1.5, dt_cfd=0.2,
             drone_speed_ms=3.0, flight_start_min_s=0.0, drone_hz=10.0,
             routing='intersection', prev_leg_weight=0.3, target_avg_frames=10,
             bc_cond='full', cond_base='enoi', no_coord_ramps=True, position_noise_m=0.020,
             obs_halflife_samples=600.0)

DIT = dict(dit_dim=384, dit_depth=12, dit_heads=6, dit_patch=6)


def make_data(cache, db, n_train, val_per_cond):
    cities, files, fc, vfiles, vc = [], [], [], [], []
    for i, (name, sp) in enumerate(SPLIT.items()):
        m = np.load(os.path.join(cache, name, 'obstacle_mask_z2000.npy')).astype(bool)
        s = DroneSampler(grid_h=m.shape[0], grid_w=m.shape[1], obstacle_mask=m,
                         lbm_to_ms=62.5, default_margin=0.1)
        cities.append(dict(name=name, mask=m, sampler=s, waypoints=s.make_traverse_path(seed=0),
                           bc_prior_db=os.path.join(db, f'db_{name}_n6_local.npz')))
        files += [npz(name, a) for a in sp['train']]; fc += [i] * len(sp['train'])
        vfiles += [npz(name, a) for a in sp['val']]; vc += [i] * len(sp['val'])
    n_train = math.ceil(n_train / len(files)) * len(files)
    tr = WindSequenceDataset(cities=cities, condition_city=fc, condition_files=files,
                             n_samples=n_train, d4_augment=True, **PROTO)
    va = WindSequenceDataset(cities=cities, condition_city=vc, condition_files=vfiles,
                             n_samples=len(vfiles) * val_per_cond, d4_augment=False, **PROTO)
    # Read the trimmed, uncompressed copy (frame 0 is t = 1750 s).
    for ds in (tr, va):
        raw = [os.path.join(cache, os.path.basename(os.path.dirname(f)) + '_raw', os.path.basename(f)[:-4])
               for f in ds.condition_files]
        ds.condition_files = raw
        ds.T_per_cond = np.array([np.load(r + '.u.npy', mmap_mode='r').shape[0] for r in raw])
        assert (ds.T_per_cond == 3751).all()
    return tr, va


def _load_raw(path):
    return np.load(path + '.u.npy', mmap_mode='r'), np.load(path + '.v.npy', mmap_mode='r')


research._load_condition_cached = _load_raw


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A('--name', required=True); A('--out', default=os.path.join(ROOT, 'results', 'runs'))
    A('--cache', default=CACHE); A('--db', default=os.path.join(ROOT, 'configs', 'db'))
    A('--opt', required=True); A('--lr', type=float, required=True)
    A('--wd', type=float, default=None); A('--momentum', type=float, default=0.9)
    A('--steps', type=int, default=8000); A('--batch', type=int, default=8)
    A('--schedule', choices=['cosine', 'constant'], default='cosine')
    A('--warmup', type=int, default=200); A('--clip', type=float, default=1.0, help='0 = off')
    A('--shear', type=float, default=2.0); A('--huber', type=float, default=None)
    A('--div-match', type=float, default=0.0)
    A('--seed', type=int, default=0); A('--workers', type=int, default=6)
    A('--val-every', type=int, default=500); A('--val-per-cond', type=int, default=16)
    A('--backbone', choices=['unet', 'dit'], default='unet')
    A('--grad-ckpt', action='store_true'); A('--no-save', action='store_true')
    a = ap.parse_args()

    out = os.path.join(a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, 'done.json')):
        print(a.name, 'already finished'); return
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device('cuda'); torch.backends.cudnn.benchmark = True

    tr, va = make_data(a.cache, a.db, a.steps * a.batch, a.val_per_cond)
    tr.set_epoch(a.seed); va.set_epoch(0)
    order = np.random.default_rng(1000 + a.seed).permutation(len(tr))[:a.steps * a.batch]
    kw = dict(batch_size=a.batch, pin_memory=True)
    tl = DataLoader(Subset(tr, order), num_workers=a.workers, prefetch_factor=4, **kw)
    vb = [b for b in DataLoader(va, num_workers=a.workers, batch_size=8)]

    n_obs = tr.obs_base + COND_CHANNELS['full']
    model = FlowMatchingModel(T_out=1, obs_channels=n_obs, geo_channels=8, geo_in_channels=2,
                              hidden=32, n_levels=4, t_emb_dim=256, grid_h=tr.H, grid_w=tr.W,
                              axial_levels=(1, 2), backbone=a.backbone, **DIT).to(dev)
    opt = optimizers.build(a.opt, model, a.lr, a.wd, a.momentum, a.warmup)
    sf = a.opt == 'sf_adamw'                        # does its own warmup, no decay
    base_lr = [g['lr'] for g in opt.param_groups]

    def lr_mult(t):
        if a.warmup and t < a.warmup:
            return (t + 1) / a.warmup
        if a.schedule == 'constant':
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (t - a.warmup) / max(1, a.steps - a.warmup)))

    loss_kw = dict(use_physics_prior=False, lambda_div=a.div_match, div_match=a.div_match > 0,
                   lambda_solid=0.5, lambda_spectral=0.01, lambda_obs=1.0, prior_projection='none')

    def modes(train):
        model.train(train)
        if sf:
            opt.train() if train else opt.eval()    # Schedule-Free: evaluate at the average

    def validate():
        """Validation loss, the same for every run: plain squared error, no shear weighting."""
        modes(False); keep = model.huber_delta; model.huber_delta = None
        tot = {'total': 0., 'data': 0.}
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            torch.manual_seed(12345); torch.cuda.manual_seed_all(12345)
            for x, y, m, _ in vb:
                x, y, m = x.to(dev), y.to(dev), m.to(dev)
                with torch.amp.autocast('cuda'):
                    d = model.flow_match_loss(y, x, m, m[:, 0] > 0.5, shear_weight=0.0, use_physics_prior=False,
                                              lambda_div=0., lambda_solid=0.5, lambda_spectral=0.01, lambda_obs=1.0)
                for k in tot: tot[k] += d[k].item() / len(vb)
        model.huber_delta = keep; modes(True)
        return tot

    def val_rmse(n=4, steps=10):
        """Wind RMSE (m/s) of sampled fields on the validation directions."""
        modes(False); se = {}
        g = torch.Generator(dev).manual_seed(777); i = 0
        with torch.no_grad():
            for x, y, m, _ in vb:
                x, y, m = x.to(dev), y.to(dev), m.to(dev); acc = 0
                fl = (m[:, 0] <= 0.5).float()[:, None, None]
                for _ in range(n):
                    z = torch.randn(y.shape, generator=g, device=dev)
                    for k in range(steps):
                        with torch.amp.autocast('cuda'):
                            v = model(z, torch.full((len(y),), k / steps, device=dev), x, m)
                        z = (z + v.float() / steps) * fl
                    acc = acc + z / n
                e = (((acc - y) ** 2).sum(1, keepdim=True) * fl).sum((1, 2, 3, 4)) / fl.sum((1, 2, 3, 4))
                for q in e.sqrt().tolist():
                    se.setdefault(int(va.cond_order[(i // va.spcc) % va.N]), []).append(q); i += 1
        modes(True)
        return float(np.mean([np.mean(v) for v in se.values()]))

    model.huber_delta = a.huber
    scaler = torch.amp.GradScaler('cuda')
    log = open(os.path.join(out, 'log.jsonl'), 'w')
    def emit(**k): log.write(json.dumps(k) + '\n'); log.flush()
    json.dump({**vars(a), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
               'n_params': sum(p.numel() for p in model.parameters())}, open(os.path.join(out, 'config.json'), 'w'), indent=1)
    modes(True); t0 = time.time(); run = []; train_s = 0.; skipped = 0; diverged = False
    v = validate(); emit(step=0, val=v['total'], val_data=v['data'])
    tick = time.time()
    for t, (x, y, m, _) in enumerate(tl):
        if not sf:
            for g, b in zip(opt.param_groups, base_lr): g['lr'] = b * lr_mult(t)
        x, y, m = (q.to(dev, non_blocking=True) for q in (x, y, m))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            d = model.flow_match_loss(y, x, m, m[:, 0] > 0.5, use_checkpoint=a.grad_ckpt,
                                      shear_weight=a.shear, **loss_kw)
        scaler.scale(d['total']).backward(); scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip if a.clip > 0 else float('inf'))
        s0 = scaler.get_scale(); scaler.step(opt); scaler.update(); skipped += scaler.get_scale() < s0
        run.append(torch.stack([d['total'].detach().float(), d['data'].float(), gn.float()]))
        if (t + 1) % 50 == 0:
            r = torch.stack(run).cpu().numpy(); run = []
            emit(step=t + 1, train=float(r[:, 0].mean()), train_data=float(r[:, 1].mean()),
                 gnorm=float(np.median(r[:, 2])), lr=opt.param_groups[0]['lr'])
            if not np.isfinite(r[:, 0]).all() or r[:, 0].mean() > 1e4:
                diverged = True; print(a.name, 'DIVERGED at', t + 1, flush=True); break
        if (t + 1) % a.val_every == 0:
            train_s += time.time() - tick; v = validate()
            emit(step=t + 1, val=v['total'], val_data=v['data'], train_s=train_s)
            print(f"{a.name} step {t+1}/{a.steps} val {v['total']:.4f} data {v['data']:.4f} "
                  f"{train_s/(t+1):.3f}s/step skipped={skipped}", flush=True)
            tick = time.time()
    res = dict(diverged=diverged, val=None, val_data=None, val_rmse=None)
    if not diverged:
        v = validate(); res.update(val=v['total'], val_data=v['data'], val_rmse=val_rmse())
        if not a.no_save:
            modes(False)
            torch.save({'model_state': {k: q.cpu() for k, q in model.state_dict().items()},
                        'epoch': a.steps, 'grid_size': tr.H, 'grid_h': tr.H, 'grid_w': tr.W, 'hidden': 32,
                        'n_levels': 4, 't_emb_dim': 256, **PROTO, 'obs_channels': n_obs, 'geo_in_channels': 2,
                        'geo_rays': False, 'obs_base_channels': tr.obs_base, 'lbm_to_ms': 62.5, 'default_margin': 0.1,
                        'flight_min_s': 220., 'flight_max_s': 260., 'intersections': None, 'start_band': None,
                        'goal_band': None, 'bc_prior_db': None, 'prior_projection': 'none', 'use_physics_prior': False,
                        'enoi_sigma': None, 'enoi_inflate': None, 'backbone': a.backbone, 'axial_levels': (1, 2), **DIT,
                        'run_args': vars(a)}, os.path.join(out, 'final.pth'))
    res.update(wall_s=time.time() - t0, train_s=train_s, s_per_step=train_s / max(1, t + 1), skipped=skipped,
               peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    json.dump(res, open(os.path.join(out, 'done.json'), 'w'), indent=1); print(a.name, res, flush=True)


if __name__ == '__main__':
    main()
