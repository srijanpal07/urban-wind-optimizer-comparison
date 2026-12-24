"""The six optimizers behind one function: build(name, model, lr, ...)."""
import torch


@torch.no_grad()
def orthogonalize(M, steps=5):
    """Newton-Schulz iteration: maps M = U S V^T approximately to U V^T.

    Quintic coefficients from Keller Jordan's Muon. Always run in fp32.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = M.float()
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class MuonAdamW(torch.optim.Optimizer):
    """Muon for weight matrices, AdamW for everything else.

    Conv kernels (out, in, kh, kw) are flattened to (out, in*kh*kw), which is
    why the PyTorch built-in (2-D only) cannot be used on this U-Net.
    A single class so that GradScaler and the LR schedule see one optimizer.
    """
    def __init__(self, groups):
        super().__init__(groups, dict(lr=1e-3, kind='adamw', momentum=0.95,
                                      betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            lr, wd = g['lr'], g['weight_decay']
            for p in g['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                p.mul_(1 - lr * wd)
                if g['kind'] == 'muon':
                    if 'm' not in st:
                        st['m'] = torch.zeros_like(p)
                    st['m'].mul_(g['momentum']).add_(p.grad)
                    u = p.grad.add(st['m'], alpha=g['momentum'])       # Nesterov
                    U = orthogonalize(u.reshape(u.size(0), -1))
                    scale = max(1.0, U.size(0) / U.size(1)) ** 0.5
                    p.add_(U.reshape(p.shape).to(p.dtype), alpha=-lr * scale)
                else:
                    b1, b2 = g['betas']
                    if 'm' not in st:
                        st['m'], st['v'], st['t'] = torch.zeros_like(p), torch.zeros_like(p), 0
                    st['t'] += 1
                    st['m'].lerp_(p.grad, 1 - b1)
                    st['v'].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    mh = st['m'] / (1 - b1 ** st['t'])
                    vh = st['v'] / (1 - b2 ** st['t'])
                    p.addcdiv_(mh, vh.sqrt().add_(g['eps']), value=-lr)


def build(name, model, lr, wd=None, momentum=0.9, warmup_steps=0, muon_aux_lr=3e-4):
    ps = list(model.parameters())
    if name == 'sgdm':
        return torch.optim.SGD(ps, lr=lr, momentum=momentum, weight_decay=wd or 0.0)
    if name == 'rmsprop':
        return torch.optim.RMSprop(ps, lr=lr, alpha=0.99, eps=1e-8, weight_decay=wd or 0.0)
    if name == 'adam':
        return torch.optim.Adam(ps, lr=lr, betas=(momentum, 0.999), weight_decay=wd or 0.0)
    if name == 'adamw':
        return torch.optim.AdamW(ps, lr=lr, betas=(momentum, 0.999),
                                 weight_decay=1e-2 if wd is None else wd)
    if name == 'sf_adamw':
        import schedulefree
        return schedulefree.AdamWScheduleFree(ps, lr=lr, betas=(momentum, 0.999),
                                              weight_decay=1e-2 if wd is None else wd,
                                              warmup_steps=warmup_steps)
    if name == 'muon':
        wd = 1e-2 if wd is None else wd
        skip = ('unet.lift.weight', 'unet.out_proj.weight',
                'unet.patch_embed.weight', 'unet.pos', 'unet.head.weight')
        mu, aux = [], []
        for n, p in model.named_parameters():
            (mu if p.dim() >= 2 and n not in skip else aux).append(p)
        return MuonAdamW([dict(params=mu, kind='muon', lr=lr, weight_decay=wd),
                          dict(params=aux, kind='adamw', lr=muon_aux_lr, weight_decay=0.0)])
    raise ValueError(name)
