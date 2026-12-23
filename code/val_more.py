"""Rescore checkpoints with train.py's validation wind RMSE, on more and different examples
(same validation directions, 4 samples x 10 steps). val_more.py <run>...  -> results/runs/<run>/val_more.json"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
from torch.utils.data import DataLoader
PER = int(os.environ.get('PER', 64)); dev = torch.device('cuda')
_, va = T.make_data(T.CACHE, os.path.join(T.ROOT, 'configs', 'db'), 54, PER); va.set_epoch(int(os.environ.get('EPOCH', 1)))
vb = list(DataLoader(va, num_workers=6, batch_size=16)); print('examples', len(va), flush=True)
for r in sys.argv[1:]:
    out = os.path.join(T.ROOT, 'results', 'runs', r); ck = torch.load(out + '/final.pth', map_location='cpu', weights_only=False)
    model = T.FlowMatchingModel(T_out=1, obs_channels=ck['obs_channels'], geo_channels=8, geo_in_channels=2, hidden=32, n_levels=4,
                                t_emb_dim=256, grid_h=ck['grid_h'], grid_w=ck['grid_w'], axial_levels=(1, 2)).to(dev)
    model.load_state_dict(ck['model_state']); model.eval()
    g = torch.Generator(dev).manual_seed(777); se, cond, i = [], [], 0
    with torch.no_grad():
        for x, y, m, _ in vb:
            x, y, m = x.to(dev), y.to(dev), m.to(dev); acc = 0; fl = (m[:, 0] <= 0.5).float()[:, None, None]
            for _ in range(4):
                z = torch.randn(y.shape, generator=g, device=dev)
                for k in range(10):
                    with torch.amp.autocast('cuda'):
                        v = model(z, torch.full((len(y),), k / 10, device=dev), x, m)
                    z = (z + v.float() / 10) * fl
                acc = acc + z / 4
            e = (((acc - y) ** 2).sum(1, keepdim=True) * fl).sum((1, 2, 3, 4)) / fl.sum((1, 2, 3, 4))
            for q in e.sqrt().tolist():
                se.append(q); cond.append(int(va.cond_order[(i // va.spcc) % va.N])); i += 1
    se, cond = np.array(se), np.array(cond); pc = [float(se[cond == c].mean()) for c in sorted(set(cond))]
    json.dump(dict(rmse=float(np.mean(pc)), per_cond=pc, per_example=se.tolist(), cond=cond.tolist()), open(out + '/val_more.json', 'w'))
    print(f'{r:26s} {np.mean(pc):.4f}  ' + ' '.join(f'{p:.3f}' for p in pc), flush=True)
