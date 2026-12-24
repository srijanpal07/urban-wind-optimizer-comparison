"""Divergence error of the one-step clean-field estimate on the 96 validation examples, same noise for every run.
val_div.py [--dit] <run>...  -> results/val_div.json or results/val_div_dit.json (RMS difference from the simulation's divergence, 1/s)"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
from torch.utils.data import DataLoader
dev = torch.device('cuda'); _, va = T.make_data(T.CACHE, os.path.join(T.ROOT, 'configs', 'db'), 54, 16); va.set_epoch(0)
vb = list(DataLoader(va, num_workers=6, batch_size=8)); res = {}
dit = '--dit' in sys.argv; net = 'runs_dit' if dit else 'runs'
for r in [a for a in sys.argv[1:] if a != '--dit']:
    ck = torch.load(f'{T.ROOT}/results/{net}/{r}/final.pth', map_location='cpu', weights_only=False)
    model = T.FlowMatchingModel(T_out=1, obs_channels=ck['obs_channels'], geo_channels=8, geo_in_channels=2, hidden=32, n_levels=4,
                                t_emb_dim=256, grid_h=ck['grid_h'], grid_w=ck['grid_w'], axial_levels=(1, 2),
                                backbone='dit' if dit else 'unet', **T.DIT).to(dev)
    model.load_state_dict(ck['model_state']); model.eval(); torch.manual_seed(12345); torch.cuda.manual_seed_all(12345)
    tot = dict(div=0., data=0., solid=0., obs=0., spectral=0.)
    with torch.no_grad():
        for x, y, m, _ in vb:
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            with torch.amp.autocast('cuda'):
                d = model.flow_match_loss(y, x, m, m[:, 0] > 0.5, shear_weight=0., use_physics_prior=False, lambda_div=1., div_match=True,
                                          lambda_solid=.5, lambda_spectral=.01, lambda_obs=1.)
            for k in tot: tot[k] += d[k].item() / len(vb)
    tot['div_rms_per_s'] = tot['div'] ** .5 / 1.5      # per cell -> per metre (1.5 m cells)
    res[r] = tot; print(r, {k: round(v, 5) for k, v in tot.items()}, flush=True)
json.dump(res, open(f'{T.ROOT}/results/val_div{"_dit" if dit else ""}.json', 'w'), indent=1)
