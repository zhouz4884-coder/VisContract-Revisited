"""R11 CPU reference only. Python 3.9+, NumPy. No model, downloads, or sample files.
Functions use already scaled, visible, post-mask logits. A scalar c is a visual logit
offset shared by all visible image keys at one read. This is not IP rescaling.
"""
import hashlib
import itertools
import json
import math
import numpy as np


def lse(x):
    return np.logaddexp.reduce(np.asarray(x, dtype=np.float64), axis=-1)


def sig(x):
    return np.exp(-np.logaddexp(0., -np.asarray(x, dtype=np.float64)))


def prob(x):
    return np.exp(x - lse(x)[..., None])


def bern(p_logit, q_logit):
    # KL(Ber(sig(p)) || Ber(sig(q))) with stable log probabilities
    x, y = np.asarray(p_logit, float), np.asarray(q_logit, float)
    return (sig(x)*(np.logaddexp(0., -y) - np.logaddexp(0., -x)) +
            sig(-x)*(np.logaddexp(0., y) - np.logaddexp(0., x)))


def fit_shift(bf, raw, weights=None, limit=8.0):
    """Fit one offset group. Pass per-observation weights giving each page equal mass."""
    bf, raw = np.broadcast_arrays(np.asarray(bf, float), np.asarray(raw, float))
    w = np.ones_like(bf) if weights is None else np.broadcast_to(np.asarray(weights, float), bf.shape)
    if not (np.all(np.isfinite([bf, raw, w])) and w.size and w.min() >= 0
            and w.sum() > 0 and np.isfinite(limit) and limit > 0):
        raise ValueError('invalid fit inputs')
    w = w/w.sum()
    def grad(c):
        y = raw+c
        diff = np.where((y>0)&(bf>0), sig(-bf)-sig(-y), sig(y)-sig(bf))
        return float(np.sum(w*diff))
    lo, hi = -float(limit), float(limit)
    if grad(0.) == 0.:
        c = 0.
    elif grad(lo) >= 0.:
        c = lo
    elif grad(hi) <= 0.:
        c = hi
    else:
        for _ in range(80):
            m = (lo+hi)/2
            if grad(m) > 0:
                hi = m
            else:
                lo = m
        c = (lo+hi)/2
    gain = np.sum(w*(bern(bf, raw)-bern(bf, raw+c)))
    identity = np.sum(w*bern(raw+c, raw)) - c*grad(c)
    return dict(c=c, boundary=bool(abs(c)>=limit-1e-12), grad=grad(c),
                kl_gain=float(gain), identity_err=float(abs(gain-identity)))


def project(alpha, m, mhat, text, logit_raw, c):
    """One head at the same BF query and text. Returns squared readout errors."""
    u = alpha*(np.asarray(m, float)-text)
    d = np.asarray(mhat, float)-text
    n = float(d@d)
    a = float(np.clip((u@d)/n, 0., 1.)) if n else 0.
    def err(b):
        v = u-b*d
        return float(v@v)
    def gap(b):
        return n*(b-a)**2+2*(b-a)*float(d@(a*d-u))
    z, h = float(sig(logit_raw)), float(sig(logit_raw+c))
    return dict(raw=err(z), corrected=err(h), floor=err(a), a_star=a,
                accessible=err(z)-err(h), remaining=err(h)-err(a),
                clip_error=max(abs(err(z)-err(a)-gap(z)),abs(err(h)-err(a)-gap(h))))


def groups(tag, glob):
    ids = sorted(glob)
    if tag == 'Q':
        if ids != list(range(28)):
            raise ValueError('check Qwen physical sources')
        return [ids[4*i:4*i+4] for i in range(7)]
    return [[s] for s in ids]


def objective_layout(width, glob, loss, cap):
    """DP at exact cost. Only valid for additive integral w_s*(k+v), global K fixed to 2."""
    n = len(width)
    costs = np.asarray(loss, float).reshape((n,5,5))
    if not np.isfinite(costs).all() or any(v != int(v) or v<=0 for v in width):
        raise ValueError('invalid costs or widths')
    states = {0: (0., ())}
    for i, w in enumerate(width):
        nxt = {}
        for cost, (risk, prefix) in states.items():
            for k in ([2] if i in glob else range(1,6)):
                for v in range(1,6):
                    j = cost+int(w)*(k+v)
                    if j > cap:
                        continue
                    z = (risk+float(costs[i,k-1,v-1]), prefix+((k,v),))
                    if j not in nxt or z<nxt[j]:
                        nxt[j] = z
        states = nxt
    if cap not in states:
        raise ValueError('exact budget infeasible')
    return [list(x) for x in states[cap][1]]


def canonical(layout):
    return hashlib.sha256(json.dumps(layout,separators=(',',':')).encode()).hexdigest()


def make_panels(tag, width, glob, loss):
    gs = groups(tag, glob)
    costs = [sum(width[i] for i in g) for g in gs]
    if not costs or len(set(costs)) != 1:
        raise ValueError('unequal group price')
    total, step = sum(width), costs[0]
    def price(x):
        return sum(w*(k+v) for w,(k,v) in zip(width,x))
    plus = objective_layout(width, glob, loss, 3*total+step)
    out = {}
    for name, high in [('A150', plus), ('A22', [[2,2] for _ in width])]:
        plans = []
        for g in gs:
            for side in ([0,1] if name == 'A22' else [0]):
                z = [v[:] for v in high]
                for i in g:
                    if z[i][side] != 2:
                        raise ValueError('prerequisite precision')
                    z[i][side] = 1
                assert price(z)==price(high)-step
                plans.append(dict(group=g,side='KV'[side],layout=z,sha=canonical(z)))
        assert len(set(j['sha'] for j in plans))==len(plans)
        out[name] = dict(high=high,high_price=price(high),low_price=price(high)-step,
                         low_bpe=(price(high)-step)/(2*total),plans=plans)
    return out


def collision_probes():
    # A pair of centered sign-code rows, in rotated coordinates. Symmetric, equal norms.
    # The two scalar codewords are represented by +/-1; an equal global rescaling is immaterial.
    q = np.array([1.,-1.])
    def sample(b):
        x = np.array([[1.+b,1.-b],[-1.-b,-1.+b]])
        d = np.sign(x)
        gain_ls = (x*d).sum(1)/(d*d).sum(1)
        gain_ip = (x*x).sum(1)/(x*d).sum(1)
        att = prob(np.r_[x@q,0.])
        return (d.tolist(),gain_ls.tolist(),gain_ip.tolist(),x.mean(0).tolist()), float(att[0]-att[1])
    a,x = sample(.5)
    b,y = sample(-.5)
    assert a==b and abs(x+y)<1e-12 and x>0
    # 64-position K min/max group. Interior entries swap, both round to the same high code.
    def uniform(a,b):
        k = np.array([-1.,1.,a,b]+[-1.]*60)
        idx = np.rint((k-k.min())/(k.max()-k.min())).astype(int)
        att = prob(np.r_[k,0.])
        return (idx.tolist(),k.min(),k.max()),float(att[2]-att[3])
    c,u = uniform(.25,.75)
    d,v = uniform(.75,.25)
    assert c==d and abs(u+v)<1e-12 and u!=0
    return dict(rot_pair_outputs=[x,y],rot_equal_prior_mse_floor=(x-y)**2/4,
                rtn_pair_outputs=[u,v],rtn_equal_prior_mse_floor=(u-v)**2/4)


def self_test():
    rng=np.random.default_rng(20261229)
    errors = dict(delta=0.,kl=0.,projection=0.,composition=0.,fit=0.)
    for _ in range(256):
        z, zr = rng.normal(size=(2,17))*3
        t = rng.normal(size=13)
        p,pr=prob(z),prob(zr)
        u,v=np.r_[z,t],np.r_[zr,t]
        bf, raw = lse(z)-lse(t),lse(zr)-lse(t)
        dkl = float(p@((z-lse(z))-(zr-lse(zr))))
        errors['delta']=max(errors['delta'],abs(raw-bf-p@(zr-z)-dkl))
        full=float(prob(u)@((u-lse(u))-(v-lse(v))))
        errors['kl']=max(errors['kl'],abs(full-bern(bf,raw)-sig(bf)*dkl))
        m,mh,tx = rng.normal(size=(3,5))
        a=project(sig(bf),m,mh,tx,raw,1.3)
        assert min(a['corrected'],a['raw'])>=a['floor']-1e-12
        errors['projection']=max(errors['projection'],a['clip_error'])
        values = rng.normal(size=(30,5))
        y = prob(np.r_[zr+(bf-raw),t])@values
        y1=sig(bf)*(pr@values[:17])+sig(-bf)*(prob(t)@values[17:])
        errors['composition']=max(errors['composition'],float(np.max(abs(y-y1))))
        b=fit_shift(z,zr,rng.random(17),limit=rng.choice([.15,8.]))
        assert b['kl_gain']>=-1e-12
        errors['fit']=max(errors['fit'],b['identity_err'])
    assert max(errors.values())<1e-10
    assert project(.7,np.ones(3),np.zeros(3),np.zeros(3),1.,2.)['accessible']==0.
    assert fit_shift([0.],[100.])['boundary'] and abs(fit_shift([0.],[0.])['c'])<1e-12
    assert abs(fit_shift([0.],[2.])['c']+2.)<1e-10
    for _ in range(12):
        risk=rng.integers(0,9,size=(3,5,5))
        layout=objective_layout([1,2,1],[1],risk,12)
        pairs=list(itertools.product(range(1,6),repeat=2))
        truth=min((sum(risk[i,k-1,v-1] for i,(k,v) in enumerate(a)),a)
                  for a in itertools.product(pairs,repeat=3)
                  if a[1][0]==2 and sum(w*sum(z) for w,z in zip([1,2,1],a))==12)
        assert [list(z) for z in truth[1]]==layout
    return dict(scope='CPU algebra and synthetic examples only',seed=20261229,
                random_trials=256,dp_checks=12,max_abs=errors,examples=collision_probes())


if __name__=='__main__':
    print(json.dumps(self_test(),indent=2,allow_nan=False))
