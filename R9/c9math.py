"""Single-page R9 arithmetic. Public entry points: teacher, forward, loss, triplet.

All logits have shape [T,V], with no batch dimension. No 11 input or reference answers.
The detached Fisher basis and scalar objectives use FP64. Attention deltas use FP32.
"""
import math
import time
from types import SimpleNamespace
import torch

SEEDS = tuple(812281700 + 1009*j for j in range(8))


def _check_finite(x):
    if not torch.isfinite(x).all():
        raise FloatingPointError('Non-finite calibration value')
    return x


def _device(p):
    return p.full[0][0].device


def readers(p):
    rule = p.model.rule
    src = [s for s in rule['sources']['global'] if rule['owner'].count(s) > 1]
    if not src:
        raise ValueError('No repeatedly read global physical source')
    S = src[-1]
    rr = [i for i, s in enumerate(rule['owner']) if s == S]
    assert rr[0] == S and all(i in rule['full'] for i in rr)
    return S, rr


@torch.no_grad()
def teacher(p, first=False):
    suffix = list(p.seq(0))
    if first:
        hist = [None]
    else:
        ans = p.teacher()[0]
        hist = list(ans['ids'][:4])
        if len(hist) < 4 and ans['eos']:
            hist.append(p.model.ends[0])
    assert 1 <= len(hist) <= 4 and suffix
    x = torch.tensor([suffix + hist[:-1]], device=_device(p), dtype=torch.long)
    assert x.size(1) < 65 and p.start + x.size(1) + 24 < p.model.rule['window']
    return x, len(hist)


def loss(zF, z, per_token=False):
    """KL(p_F||p_z) per token or its mean. Leading action axes broadcast."""
    lp = zF.detach().double().log_softmax(-1)
    k = (lp.exp() * (lp - z.double().log_softmax(-1))).sum(-1)
    return k if per_token else k.mean(-1)


def fisher(p, x, y):
    p, x, y = p.double(), x.double(), y.double()
    cx = x - (p*x).sum(-1, keepdim=True)
    cy = y - (p*y).sum(-1, keepdim=True)
    return (p*cx*cy).sum(-1).mean(-1) * .5


@torch.no_grad()
def bucket(p, budget=8, info=False):
    """[P,T,V] independent time rows. Stable ties by ascending token id.

    Reflect normalized group masses to -e_tail and drop the last row. Construct
    singleton rows sparsely in the vocabulary dimension, then mix by Householder.
    """
    p = p.detach().double()
    T, V = p.shape
    assert T <= budget and budget <= T*(V-1)
    assert p.min() >= 0 and torch.allclose(p.sum(-1), p.new_ones(T), atol=2e-10, rtol=2e-6)
    p = p / p.sum(-1, keepdim=True)
    W = p.new_zeros(budget, T, V)
    meta = []
    off = 0
    ranked = p.argsort(dim=-1, descending=True, stable=True)
    for t in range(T):
        k = budget//T + int(t < budget % T)
        ix = ranked[t, :k]
        tail = p[t].clone()
        tail[ix] = 0.
        mass = torch.cat((p[t, ix], tail.sum().view(1)))
        raw = -mass.sqrt()[:, None] * p[t]
        raw[torch.arange(k, device=p.device), ix] += mass[:-1].sqrt()
        raw[-1] += tail / mass[-1].sqrt().clamp_min(torch.finfo(p.dtype).tiny)
        u = mass.sqrt()
        u[-1] += 1
        u = u / u.norm()
        W[off:off+k, t] = (raw[:-1] - 2*u[:-1, None]*(u @ raw)[None]) / math.sqrt(2*T)
        if info:
            meta.append(dict(t=t, k=k, top=ix.tolist(), mass=mass.tolist(), tail=float(mass[-1])))
        off += k
    return (W, meta) if info else W


@torch.no_grad()
def random_rows(p, seed, P=8):
    p = p.detach().double()
    T, V = p.shape
    # Sequential independent signs also match R8's draw shape for the first seed.
    gen = torch.Generator(device=p.device).manual_seed(seed)
    rows = []
    for _ in range(P):
        sign = torch.randint(0, 2, (1, T, V), device=p.device,
                             generator=gen, dtype=torch.int32)[0]
        d = p.sqrt() * (2*sign-1)
        rows.append((d - p*d.sum(-1, keepdim=True)) / math.sqrt(2*T*P))
    return torch.stack(rows)


def project(W, x):
    assert W.shape[-2:] == x.shape[-2:]
    return x.double().flatten(-2) @ W.double().flatten(-2).T


def _visual(q, kv, s):
    """Scaled grouped q [h,gL,D], ordered by physical head, group, then position."""
    k, v = (u[0, :, s:].float() for u in kv)
    logits = q @ k.transpose(-1, -2)
    return logits.softmax(-1) @ v, logits.logsumexp(-1, keepdim=True)


def _arrange(y, L):
    h, gl, d = y.shape
    return y.reshape(1, h*gl//L, L, d).transpose(1, 2).contiguous()


@torch.no_grad()
def _anchor_info(q, k, v, kv, s, output):
    h, gl, d = q.shape
    L = k.size(2)
    assert gl % L == 0
    m, logz = _visual(q, kv, s)
    tk = torch.cat((kv[0][:, :, :s], k), 2)[0].float()
    tv = torch.cat((kv[1][:, :, :s], v), 2)[0].float()
    text = q @ tk.transpose(-1, -2)
    text[..., -L:] += torch.full((L, L), -torch.inf, device=q.device).triu_(1).repeat(gl//L, 1)
    a = (logz-text.logsumexp(-1, keepdim=True)).sigmoid()
    t = text.softmax(-1) @ tv
    y = _arrange(t + a*(m-t), L)
    return a, (y-output.float()).abs().max()


class Capture:
    """Delegate to R8 Read without changing the BF16 attention calculation."""
    def __init__(self, p, blocks, watch=(), grad=False, delta=None):
        import engine4 as e
        self.base = e.Read
        self.page, self.watch, self.grad, self.delta = p, tuple(watch), grad, delta
        self.q, self.alpha, self.leaf, self.check = {}, {}, {}, {}
        device = _device(p)
        owners = p.model.rule['owner']
        assert len(blocks) == len(p.full) == len(p.model.rule['price'])
        empty = torch.empty(0, dtype=torch.long, device=device)
        def positions(offset, n, batch):
            return torch.arange(offset, offset+n, device=device)[None].expand(batch, -1)
        prefix = SimpleNamespace(model=p.model, positions=positions, start=p.start,
                                 blocks=[blocks[i] for i in owners], lose=empty, keep=empty)
        self.base.__init__(self, prefix, [[]], comp=False)

    def __call__(self, mod, q, k, v, attention_mask=None, **kw):
        y, w = self.base.__call__(self, mod, q, k, v, attention_mask, **kw)
        i = self.page.model.layers.get(id(mod))
        if self.delta is not None and i in self.delta:
            assert self.delta[i].shape == y.shape
            return (y.float()+self.delta[i].float()).to(y.dtype), w
        if i not in self.watch:
            return y, w
        assert not kw.get('dropout', 0) and not kw.get('softcap', None)
        assert not self.history and q.size(0) == 1 and i not in self.q
        h, L, d = k.shape[1:]
        assert q.size(1) % h == 0 and q.size(2) == L
        self.q[i] = q[0].detach().float().reshape(h, -1, d)*kw['scaling']
        if self.grad:
            self.alpha[i], self.check[i] = _anchor_info(
                self.q[i], k, v, self.p.blocks[i], self.page.s, y)
            leaf = torch.zeros_like(y, requires_grad=True)
            self.leaf[i] = leaf
            y = y + leaf
        return y, w

    def run(self, x, T):
        assert x.ndim == 2 and x.shape[0] == 1 and 1 <= T <= x.shape[1]
        assert self.page.start+x.size(1)+24 < self.page.model.rule['window']
        z = self.base.forward(self, x, last=T)[0][0]
        assert list(self.q) == list(self.watch)
        return z


@torch.no_grad()
def forward(p, x, T, layout=None):
    return Capture(p, p.full if layout is None else p.layout(layout)).run(x, T)


@torch.no_grad()
def response(p, x, T, blocks, rr):
    ctrl = Capture(p, blocks, rr)
    z = ctrl.run(x, T)
    return z, ctrl.q


@torch.enable_grad()
def jacobian(p, x, T, blocks, rr, W):
    """Only P VJPs. A row differentiates all S readers and all suffix positions."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError('Construct the calibration pages outside torch.inference_mode()')
    ctrl = Capture(p, blocks, rr, grad=True)
    z = ctrl.run(x, T)
    assert tuple(ctrl.leaf) == tuple(rr)
    leaves = tuple(ctrl.leaf[i] for i in rr)
    values = {i: [] for i in rr}
    for j, w in enumerate(W):
        grads = torch.autograd.grad(z, leaves, grad_outputs=w.to(z.dtype),
                                    retain_graph=j+1 < len(W))
        for i, g in zip(rr, grads):
            values[i].append(g.detach().float().reshape(-1))
    J = {i: _check_finite(torch.stack(values[i])) for i in rr}
    return z.detach(), ctrl.q, ctrl.alpha, J, ctrl.check


@torch.no_grad()
def local_H(p, L, qc, qu, alpha, ckv, vkv):
    """Actual four local reads. Return alpha_c H at the pre-Wo injection sites."""
    out = {}
    for i in qc:
        def diff(kv):
            return _visual(qu[i], kv, p.s)[0] - _visual(qc[i], kv, p.s)[0]
        out[i] = _arrange(alpha[i]*(diff(vkv)-diff(ckv)), L)
    return out


def project_H(J, H, rr):
    per = torch.stack([J[i] @ H[i].reshape(-1).float() for i in rr]).double()
    return per[1:].sum(0), per.sum(0), per


def correction(a, d, e, h):
    return (2*(a+d+e)*h + h.square()).sum(-1)

def _floats(**kwargs):
    return {k: float(v) for k, v in kwargs.items()}


@torch.no_grad()
def predictions(zF, zc, zu, zv, h_later, h_all, W):
    """Three measured cells, no joint response. One scalar record per page."""
    p = zF.double().softmax(-1)
    a0, d0, e0 = zc.double()-zF, zu.double()-zc, zv.double()-zc
    a, d, e = [project(W, x) for x in (a0, d0, e0)]
    dc, du, dv = [loss(zF, x) for x in (zc, zu, zv)]
    plus = loss(zF, zu.double()+zv.double()-zc)
    g0 = du-dc
    G = plus-du-dv+dc
    rl, ra = [correction(a, d, e, h) for h in (h_later, h_all)]
    uf = fisher(p, a0+d0, a0+d0)-fisher(p, a0, a0)
    vf = fisher(p, a0+e0, a0+e0)-fisher(p, a0, a0)
    up = ((a+d).square()-a.square()).sum()
    vp = ((a+e).square()-a.square()).sum()
    cross = 2*(d*e).sum()
    ff = 2*fisher(p, d0, e0)
    out = _floats(Dc=dc, Du=du, Dv=dv, Dplus=plus, g0=g0, G=G, g1_CG=g0+G,
                  R_later=rl, R_all=ra, g1_CH=g0+G+rl, g1_CH_all=g0+G+ra,
                  F_u=uf, F_v=vf, F_cross=ff, F_g1=uf+ff,
                  P_u=up, P_v=vp, P_cross=cross, P_g1=up+cross,
                  P_g1_CH=up+cross+rl, P_g1_CH_all=up+cross+ra,
                  lost_d=fisher(p,d0,d0)-(d*d).sum(), lost_e=fisher(p,e0,e0)-(e*e).sum())
    if not all(math.isfinite(v) for v in out.values()):
        raise FloatingPointError(out)
    out.update({k: v.tolist() for k,v in dict(a=a,d=d,e=e,h_later=h_later,h_all=h_all).items()})
    return out


@torch.no_grad()
def finite_difference(p, x, T, blocks, zF, zc, zu, zv, W, H, h, rr, later=True,
                      steps=(.25, .5, 1., 2.)):
    """Finite differences in FP32 with an explicit cast at the BF16 model boundary."""
    base = zu.double()+zv.double()-zc
    dirs = {i:H[i] for i in (rr[1:] if later else rr)}
    out = []
    for eps in steps:
        vals = []
        for side in (1., -1.):
            delta = {i: v*(side*eps) for i,v in dirs.items()}
            vals.append(Capture(p,blocks,delta=delta).run(x,T))
        jh = (vals[0].float() - vals[1].float())/(2*eps)
        ph = project(W,jh)
        den = ph.norm()*h.norm()
        row = _floats(step=eps, fd_norm=ph.norm(), h_norm=h.norm(), diff=(ph-h).norm(),
                      kl_at_plus=loss(zF,base+jh)-loss(zF,base), logit_norm=jh.norm(),
                      plus_perturb=(vals[0]-zc).norm(), minus_perturb=(vals[1]-zc).norm())
        row.update(projected=ph.tolist(), cosine=float(ph@h/den) if float(den)>0 else None)
        out.append(row)
    return out


@torch.no_grad()
def audit_h(p,x,T,blocks,zF,zc,zu,zv,rr,H,W,h_later,index,extra_budget=12):
    """Additional independent VJPs on a fixed micro-sample. No joint forward."""
    pF = zF.double().softmax(-1)
    bases = [('K'+str(extra_budget), bucket(pF,extra_budget))]
    bases.extend(('rand'+str(seed+index), random_rows(pF,seed+index)) for seed in SEEDS[:2])
    out = {}
    for name, M in bases:
        z, _, _, J, _ = jacobian(p,x,T,blocks,rr,M)
        assert torch.equal(z,zc)
        hl, ha, each = project_H(J,H,rr)
        out[name] = predictions(zF,zc,zu,zv,hl,ha,M)
        out[name]['per_reader'] = each.tolist()
        del J
    out['finite_later'] = finite_difference(p,x,T,blocks,zF,zc,zu,zv,W,H,h_later,rr)
    out['extra_vjp'] = sum(len(b) for _,b in bases)
    out['extra_forward'] = len(bases)+2*len(out['finite_later'])
    return out


@torch.no_grad()
def triplet(p,x,T,zF,L00,L10,L01,budget=7,audit=False,index=0):
    """Blind, same-page three-cell interaction. Other changed columns are NOT in H."""
    started = time.perf_counter()
    S, rr = readers(p)
    assert tuple(L00[S])==tuple(L10[S])
    blocks = p.layout(L00)
    prob = zF.double().softmax(-1)
    W, meta = bucket(prob,budget,info=True)
    zc = forward(p,x,T,L00)
    z0, qc, alpha, J, err = jacobian(p,x,T,blocks,rr,W)
    if not torch.equal(z0,zc):
        raise ArithmeticError('VJP replay changed anchor logits by '+str(float((z0-zc).abs().max())))
    zu, qu = response(p,x,T,p.layout(L10),rr)
    bv = p.layout(L01)
    zv = Capture(p,bv).run(x,T)
    H = local_H(p,x.size(1),qc,qu,alpha,blocks[S],bv[S])
    hl, ha, each = project_H(J,H,rr)
    res = predictions(zF,zc,zu,zv,hl,ha,W)
    res.update(S=S,readers=rr,per_reader=each.tolist(),basis=meta,
               alpha_H_norm=[float(H[i].norm()) for i in rr],
               delta_q=[float((qu[i]-qc[i]).norm()) for i in rr],
               alpha_mean=[float(alpha[i].mean()) for i in rr],
               attention_error=[float(err[i]) for i in rr],
               uncaptured_columns=[i for i,(a,b) in enumerate(zip(L00,L01))
                                   if i!=S and tuple(a)!=tuple(b)],
               vjp_rows=budget, forward_calls=4, length=x.size(1), T=T,
               zero_sum=float(W.sum(-1).abs().max()), seed_index=index)
    if audit:
        res['audit'] = audit_h(p,x,T,blocks,zF,zc,zu,zv,rr,H,W,hl,index)
        res['random_logits'] = {}
        zero = torch.zeros(8,dtype=torch.float64,device=zc.device)
        for seed in SEEDS:
            rows = random_rows(prob,seed+index)
            temp = predictions(zF,zc,zu,zv,zero,zero,rows)
            res['random_logits'][str(seed+index)] = {k:temp[k] for k in ('P_u','P_v','P_cross','P_g1')}
    if zc.is_cuda:
        torch.cuda.synchronize(zc.device)
    res['elapsed_s'] = time.perf_counter()-started
    return res

