"""R13 fixed BF teacher, first prediction only. No IDs, histories or data access.

site takes one reader, common BF state, final visible logits in logical order.
page takes all its sites. The frozen CAL packet has one real turn, DEV has two.
calibration takes CAL pages for ONE model and gives the fixed layer denominators.
summary pools additive quantities before ratios. No task score enters this file.
"""
from __future__ import annotations
import math
import statistics
import torch
import opt13final as opt13


ORDERS = ("00", "10", "01", "11")  # reverse exact score ties in L, H
FEATURES = ("B_F", "d2", "top1", "KL_in")
RAYS = ("R", "R_star", "P_r", "X_r")


def _sq(x):
    return x.square().sum(-1)


def _dot(x, y):
    return (x * y).sum(-1)


def _order(z, reverse):
    if reverse:
        return z.size(-1) - 1 - z.flip(-1).argsort(dim=-1, descending=True, stable=True)
    return z.argsort(dim=-1, descending=True, stable=True)


def _scatter(w, order):
    return torch.empty_like(w).scatter_(1, order, w)


def _read(w, v):
    return (w[:, None, :] @ v).squeeze(1)


def _eta(zl, zh, low, high, weights, alpha):
    """pi[low[j]]=high[j]. Inverse transport gives inv[low[j]]=x[high[j]]."""
    orders = ((low, _order(zl, True)), (high, _order(zh, True)))
    out = {"L": {}, "H": {}}
    for code in ORDERS:
        lo, hi = [order[int(b)] for order, b in zip(orders, code)]
        for k, w, a in zip(("L", "H"), weights, alpha):
            x, y = _scatter(w, lo), _scatter(w, hi)
            inv = _scatter(x.gather(1, hi), lo)
            out[k][code] = {
                "num": .5 * _dot(a, (y-inv).abs().sum(-1)),
                "den": _dot(a, (y-x).abs().sum(-1)),
            }
    return out


def _ray(h, target, mu, *, project=False):
    n = _sq(h)
    scale = torch.maximum(_sq(mu), _sq(mu+h)).clamp_min(1.)
    ok = n > 1e-16 * scale
    den = torch.where(ok, n, 1.)
    b = (_dot(h, target)/den).clamp_min(0.) if project else (_sq(target)/den).sqrt()
    return torch.where(ok, b, 1.), ok


def _ray_record(gain, ok, target, alpha):
    energy = _sq(target)
    weighted = alpha.square()*energy
    outside = ok & ((gain < .5) | (gain > 2.))
    return dict(gain=gain, valid=ok, outside=outside.sum(),
                target_energy=energy.sum(), fallback_energy=(energy*~ok).sum(),
                outside_energy=(energy*outside).sum(),
                weighted_energy=weighted.sum(), weighted_fallback=(weighted*~ok).sum(),
                weighted_outside=(weighted*outside).sum())


def _fit_row(z, zf, logzt, t, mu, m, mf, f):
    """T,R,S transfer candidates against the same BF target for 12 and 21.

    Keep exact per-head values to take a single pooled median for each layer.
    Infinite logit corrections cannot be deployed. A zero mass S is independent
    of b. With no text, mass is one and gain remains identifiable.
    """
    no_text = logzt is None
    gain, good = _ray(m-mu, mf-mu, mu)
    s = opt13.s_project(t, mu, m, f, no_text=no_text)
    a = s["a"].reshape(-1)
    if no_text:
        bias = bias_s = torch.zeros_like(a)
        has_mass = has_s_mass = torch.zeros_like(good)
    else:
        ell = z.logsumexp(-1)
        bias = zf.logsumexp(-1)-ell
        has_mass = torch.isfinite(bias)
        has_s_mass = (a > 0) & (a < 1)
        bias_s = torch.logit(torch.where(has_s_mass, a, .5))-(ell-logzt)
    return dict(bias=bias, bias_valid=has_mass, gain=gain, gain_valid=good,
                S_bias=bias_s, S_bias_valid=has_s_mass, S_gain=s["b"].reshape(-1),
                S_gain_valid=good & (a > 0))


def _to_host(tree):
    """Copy small statistics in one transfer. No activation leaves this routine."""
    fields = []
    def visit(d):
        for k, v in d.items():
            if isinstance(v, dict):
                visit(v)
            elif torch.is_tensor(v):
                fields.append((d, k, v))
    visit(tree)
    if not fields:
        return tree
    vals = torch.cat([v.double().reshape(-1) for _, _, v in fields]).cpu().numpy()
    if not all(map(math.isfinite, vals)):
        raise ArithmeticError("nonfinite R13 teacher statistics")
    start = 0
    for d, key, v in fields:
        stop = start + v.numel()
        x = vals[start:stop].reshape(v.shape)
        if not v.is_floating_point():
            x = x.astype(bool if v.dtype == torch.bool else int)
        d[key] = x.tolist()
        start = stop
    return tree


@torch.inference_mode()
def site(layer, turn, zF, zL, zH, vF, v2, mu, t, logZt, W, *, v1=None,
         cal=False, steps=256, temperatures=None, cpu_check=False):
    """z* [H,N], v* [H,N,D], mu,t [H,D], logZt [H] or None, W [O,H*D].

    All rows of a site share visibility. A sliding reader with no visible visual
    rows has zero update, contributes no head to eta or the Q gate, and is kept.
    No-text sites use a=1, t=0. W is o_proj.weight, without its common bias.
    Optional temperatures is an empty dict for a post-gate CAL rerun only.
    """
    H, N = zF.shape
    D = mu.shape[-1]
    if (H < 1 or D < 1 or zL.shape != zF.shape or zH.shape != zF.shape or
            mu.shape != (H, D) or W.ndim != 2 or W.shape[1] != H*D or
            any(v.shape != (H,N,D) for v in (vF,v2,v1) if v is not None)):
        raise ValueError("R13 expects visible visual rows and expanded heads")
    if turn not in ((1,) if cal else (1,2)) or ((temperatures is not None or cpu_check) and not cal):
        raise ValueError("invalid teacher turn or calibration route")
    no_text = logZt is None
    row = dict(layer=int(layer), turn=int(turn), cal=bool(cal), heads=H, N=N,
               no_text=no_text, steps_limit=int(steps) if cal else None,
               bf_update2=0., **{key: 0. for key in FEATURES})
    if not N:
        if cpu_check:
            row["cpu_check"] = dict(layer=int(layer),head=0,status="empty_visual")
        return row
    if no_text:
        t = torch.zeros_like(mu, dtype=torch.float64)
    else:
        if t.shape != (H,D) or logZt.numel() != H:
            raise ValueError("invalid nonvisual partition")
        t, logZt = t.double(), logZt.double().reshape(H)
    mu, v2 = mu.double(), v2.double()
    zf, zl, zh = (z.double() for z in (zF,zL,zH))
    z = torch.stack((zf,zl,zh))
    lf, ll, lh = z.log_softmax(-1).unbind()
    pf, pl, ph = lf.exp(), ll.exp(), lh.exp()
    alphas = z.new_ones((3,H)) if no_text else (z.logsumexp(-1)-logZt).sigmoid()
    af, al, ah = alphas.unbind()
    low, high = _order(zl, False), _order(zh, False)
    wl, wh = pl.gather(1, low), ph.gather(1, high)
    row["eta"] = _eta(zl, zh, low, high, (wl,wh), (al,ah))
    row["ties"] = {k: (v[:,1:] == v[:,:-1]).any(-1).sum()
                   for k,v in (("L",zl.gather(1,low)), ("H",zh.gather(1,high)))}
    lp_lh = _scatter(ll.gather(1,low), high)
    row.update(top1=(low[:,0] != high[:,0]).double().mean(),
               KL_in=_dot(pf, lp_lh-ll).mean(),
               KL_LLH_LLL=_dot(lp_lh.exp(), lp_lh-ll).mean(),
               KL_HHH_LLL=_dot(ph, lh-ll).mean())

    def mix(a, m):
        return t + a[:,None]*(m-t)
    mf = _read(pf, vF.double())
    f = mix(af, mf)
    m = dict(LL=_read(pl,v2), LH=_read(_scatter(wl,high),v2),
             HL=_read(_scatter(wh,low),v2), HH=_read(ph,v2))
    y = {a+bc: mix(alpha, mm) for a,alpha in (("L",al),("H",ah)) for bc,mm in m.items()}
    for end, weights, a in (("L",wl,al),("H",wh,ah)):
        inv = _scatter(_scatter(weights,low).gather(1,high),low)
        y[end+end+"I"] = mix(a,_read(inv,v2))
    if v1 is not None:
        m21 = _read(ph, v1.double())
        y["21"] = mix(ah, m21)
    LLL, HHH, HHL = y["LLL"], y["HHH"], y["HHL"]
    if cal:
        row["fit"] = {"12": _fit_row(zl,zf,logZt,t,mu,m["LL"],mf,f)}
        if v1 is not None:
            row["fit"]["21"] = _fit_row(zh,zf,logZt,t,mu,m21,mf,f)
        if temperatures is not None:
            _temp_sample(temperatures, layer, zf, zl, zh)
    target = m["HH"] - mu
    row["rays"] = {}
    for label, bc in zip(RAYS, ("LL","LL","HL","LH")):
        h = m[bc]-mu
        gain, ok = _ray(h,target,mu,project=label=="R_star")
        y[label] = mix(ah,mu+gain[:,None]*h)
        row["rays"][label] = _ray_record(gain,ok,target,ah)

    vl = v2.gather(1, low[:,:,None].expand(-1,-1,D))
    if cal:
        sol = opt13.q_project(vl,t,mu,m["LL"],HHH,LLL,HHL,no_text=no_text,steps=steps)
        y["Q"] = sol["Q"]
        active = ~sol["degenerate"]
        row["Q"] = dict(n=active.sum(), degenerate=(~active).sum(),
                        degenerate_ES=(sol["ES"]*~active).sum(),
                        unconverged=(active & ~sol["converged"]).sum(),
                        steps_max=sol["steps"].max(),
                        **{k: (sol[k]*active).sum() for k in ("ES","lower","upper")})
        if cpu_check:
            args = [a[:1].cpu() for a in (vl,t,mu,m["LL"],HHH,LLL,HHL)]
            ref = opt13.q_project(*args,no_text=no_text,rtol=1e-7,steps=4096,backend="torch")
            keys = ("ES","lower","upper","converged","degenerate","steps")
            checks = {kind:{k:obj[k][0].item() for k in keys}
                      for kind,obj in (("main",sol),("cpu",ref))}
            a,b = checks["main"],checks["cpu"]
            tol = 256.*torch.finfo(torch.float64).eps*max(1.,a["ES"],b["ES"])
            overlap = max(a["lower"],b["lower"]) <= min(a["upper"],b["upper"])+tol
            if not overlap or abs(a["ES"]-b["ES"]) > tol:
                raise ArithmeticError(("inconsistent CPU head Q bounds",layer,checks,tol))
            row["cpu_check"] = dict(layer=int(layer),head=0,overlap=overlap,atol=tol,
                                    status="checked",**checks)
    else:
        sol = opt13.s_project(t,mu,m["LL"],HHH,no_text=no_text)
    y["S"] = sol["S"]
    wd = W.double()
    # Even on CAL the separately fitted head vectors supply only a feasible
    # joint point. The supporting plane is computed after summing projections.
    row["joint"] = opt13.joint_bound(wd,vl,t,mu,HHH,y.get("Q",y["S"]),no_text=no_text)
    head = torch.stack([f, *y.values()])
    # Project centered outputs so common t and o_proj bias cancel exactly.
    joint = ((head-t).flatten(1) @ wd.T)
    j = dict(zip(("F", *y.keys()), joint.unbind()))
    d = j["LLH"]-j["LLL"]
    dw, k = j["HHL"]-j["HLL"], j["HHH"]-j["HHL"]
    h_d, h_k = HHL-y["HLL"], HHH-HHL
    row.update(bf_update2=_sq(j["F"]), d2=_sq(d),
               B_F=2*_dot(j["F"]-j["LLL"],d)-_sq(d),
               comp_joint=_sq(dw)+2*_dot(dw,k),
               comp_head=(_sq(h_d)+2*_dot(h_d,h_k)).sum())
    for ref, ref_y in (("BF",f),("HHH",HHH)):
        jt = j["F" if ref=="BF" else ref]
        row["head_"+ref] = {name:_sq(value-ref_y).sum() for name,value in y.items()}
        row["joint_"+ref] = {name:_sq(j[name]-jt) for name in y}
    row["mass_identity"] = torch.stack([
        _sq(ah[:,None]*(y["L"+b+"H"]-y["L"+b+"L"])-
            al[:,None]*(y["H"+b+"H"]-y["H"+b+"L"])).max().sqrt() for b in "LH"]).max()
    row = _to_host(row)
    _audit(row)
    return row


def _audit(r):
    e = r["head_HHH"]
    f, j = r["joint_BF"], r["joint_HHH"]
    def close(x, y):
        return abs(x-y) <= 1e-9*(1.+abs(x)+abs(y))
    if not (close(r["B_F"], f["LLL"]-f["LLH"]) and
            close(r["comp_joint"],j["HLL"]-j["HHL"]) and
            close(r["comp_head"],e["HLL"]-e["HHL"]) and
            close(r["joint"]["upper"], j["Q" if r["cal"] else "S"])):
        raise ArithmeticError("R13 inconsistent common-state identity")
    if (r["mass_identity"] > 1e-9*(1.+math.sqrt(e["LLL"]+e["HLL"])) or
            e["S"] > e["LLL"]+1e-9*(1.+e["LLL"]) or
            e["R_star"] > min(e["HLL"], e["R"])+1e-9*(1.+e["HLL"]) or
            r["joint"]["lower"] > r["joint"]["upper"]+1e-9*(1.+r["joint"]["upper"])):
        raise ArithmeticError("R13 non-nested solution or failed mass identity")
    if r["cal"]:
        q = r["Q"]
        if not (-1e-12 <= q["lower"] <= q["upper"]+1e-9*(1.+q["ES"])
                and q["upper"] <= q["ES"]+1e-9*(1.+q["ES"])):
            raise ArithmeticError("R13 invalid Q bracket")


def _ratio(a, b):
    return a/b if b > 0 else None


def _pool_eta(rows):
    out = {}
    for end in "LH":
        totals = {c: {key: math.fsum(r["eta"][end][c][key] for r in rows)
                      for key in ("num","den")} for c in ORDERS}
        values = {c:_ratio(v["num"],v["den"]) for c,v in totals.items()}
        out[end] = {"totals":totals, "values":values,
                    "pass":all(v is not None and v >= .20 for v in values.values())}
    return out


def _pool_q(rows):
    q = {k:sum(r["Q"][k] for r in rows) for k in ("n","degenerate","unconverged")}
    q.update({k:math.fsum(r["Q"][k] for r in rows)
              for k in ("ES","lower","upper","degenerate_ES")})
    es, lo, hi = q["ES"], q["lower"], q["upper"]
    budget = min((r["steps_limit"] for r in rows),default=0)
    if not q["n"]:
        label, trigger = "all_degenerate", False
    elif hi <= .9*es:
        label, trigger = "trigger", True
    elif lo > .9*es:
        label, trigger = "no_trigger", False
    elif budget < 4096:
        label, trigger = "refine", None
    else:
        label, trigger = "exploratory", True
    q.update(decision=label,trigger=trigger,steps_limit=budget,
             steps_max=max((r["Q"]["steps_max"] for r in rows),default=0),
             gap=hi-lo, gap_over_ES=_ratio(hi-lo,es),
             unconverged_rate=_ratio(q["unconverged"],q["n"]))
    return q


def _pool_rays(rows):
    result = {}
    for name in RAYS:
        v = [r["rays"][name] for r in rows]
        n = sum(len(t["valid"]) for t in v)
        gains = sorted(g for t in v for g, ok in zip(t["gain"],t["valid"]) if ok)
        row = {k:math.fsum(t[k] for t in v) for k in (
            "target_energy","fallback_energy","outside_energy",
            "weighted_energy","weighted_fallback","weighted_outside")}
        pct = {}
        if gains:
            for p in (0,5,25,50,75,95,100):
                x = (len(gains)-1)*p/100.
                i = int(x)
                pct[str(p)] = gains[i]+(x-i)*(gains[math.ceil(x)]-gains[i])
        row.update(n=n, fallback=n-len(gains), fallback_rate=_ratio(n-len(gains),n),
                   outside=sum(t["outside"] for t in v), gain_percentiles=pct,
                   outside_fraction=_ratio(row["outside_energy"],row["target_energy"]))
        result[name] = row
    return result


def _pool(sites, cal):
    rows = [s for s in sites if s["N"]]
    sums = {k:math.fsum(r[k] for r in rows) for k in ("comp_joint","comp_head")}
    joint = {k:math.fsum(r["joint"][k] for r in rows) for k in ("lower","upper")}
    joint["anchor"] = "Q" if cal else "S"
    for k in ("head_HHH","head_BF","joint_HHH","joint_BF"):
        names = tuple(rows[0][k]) if rows else ()
        if any(set(s[k]) != set(names) for s in rows):
            raise ValueError("mixing different teacher conditions")
        sums[k] = {name:math.fsum(r[k][name] for r in rows) for name in names}
    return dict(eta=_pool_eta(rows),Q=_pool_q(rows) if cal else None,
                rays=_pool_rays(rows),joint=joint,sums=sums,
                visible_heads=sum(r["heads"] for r in rows),
                empty_visual_sites=len(sites)-len(rows),
                no_text_sites=sum(r["no_text"] for r in rows),
                cpu_check=[r["cpu_check"] for r in sites if "cpu_check" in r],
                ties={k:sum(r["ties"][k] for r in rows) for k in "LH"})


def page(sites, denom=None, *, cal=None):
    """Reduce a single model/page. Keep both zero updates and masked readers.

    Only the two continuous energy features are normalized. All four features
    use the same fixed CAL layer set, then equal weight over real turns.
    An absent denominator on DEV is an error. A wholly inactive model is
    retained with null predictions. CAL pages are never scored as predictions.
    """
    sites = sorted(sites, key=lambda s: (s["turn"],s["layer"]))
    if not sites:
        raise ValueError("missing teacher sites")
    if cal is None:
        cal = sites[0]["cal"]
    if any(s["cal"] != cal for s in sites):
        raise ValueError("mixed CAL/DEV teacher records")
    turns = (1,) if cal else (1,2)
    layers = sorted({s["layer"] for s in sites})
    if [(s["turn"],s["layer"]) for s in sites] != [(t,l) for t in turns for l in layers]:
        raise ValueError("missing or repeated teacher site")
    features = dict.fromkeys(FEATURES)
    skipped, per_turn = [], {}
    if not cal:
        if denom is None:
            raise ValueError("missing frozen CAL layer denominator")
        den = {int(k):float(v) for k,v in denom.items()}
        if sorted(den) != layers or any(not math.isfinite(x) or x < 0 for x in den.values()):
            raise ValueError("layer set differs from CAL or invalid denominator")
        skipped = [l for l in layers if den[l] <= 1e-12]
        if len(skipped) != len(layers):
            for t0 in turns:
                group = [s for s in sites if s["turn"] == t0 and s["layer"] not in skipped]
                per_turn[str(t0)] = {
                    k:statistics.fmean(s[k]/(den[s["layer"]] if k in ("B_F","d2") else 1.)
                                       for s in group) for k in FEATURES}
            features = {k:statistics.fmean(r[k] for r in per_turn.values()) for k in FEATURES}
    return dict(cal=bool(cal),layers=layers,sites=sites,features=features,
                turns=per_turn,skipped=skipped,**_pool(sites,cal))


def summary(pages):
    """Pool fixed BF reads for one model. The caller checks parent membership."""
    pages = list(pages)
    if not pages:
        raise ValueError("no pages")
    cal, layers = pages[0]["cal"], pages[0]["layers"]
    if any(r["cal"] != cal or r["layers"] != layers for r in pages):
        raise ValueError("mixed split or unequal layer sets")
    return dict(n_pages=len(pages),cal=cal,layers=layers,
                **_pool([s for p in pages for s in p["sites"]],cal))


def _fit_layer(rows, side):
    vals = [r["fit"][side] for r in rows if r["N"] and side in r["fit"]]
    n = sum(r["heads"] for r in rows)
    med, counts = {}, {}
    for k in ("bias","gain","S_bias","S_gain"):
        sample = [x for r in vals for x,ok in zip(r[k],r[k+"_valid"]) if ok]
        med[k] = statistics.median(sample) if sample else (1. if "gain" in k else 0.)
        counts[k] = dict(n=len(sample), skipped=n-len(sample))
    return dict(T=dict(bias=med["bias"]), R=dict(bias=med["bias"],gain=med["gain"]),
                S=dict(bias=med["S_bias"],gain=med["S_gain"]), counts=counts)


def calibration(pages):
    """Called on the single-model CAL panel only. No DEV fallback."""
    pages = list(pages)
    out = summary(pages)
    if not out["cal"]:
        raise ValueError("refuse to calibrate from DEV")
    by = {str(l):[] for l in out["layers"]}
    for p in pages:
        for s in p["sites"]:
            by[str(s["layer"])].append(s)
    den = {k:statistics.fmean(s["bf_update2"] for s in rows) for k,rows in by.items()}
    out.update(denom=den, skipped=[int(k) for k,x in den.items() if x <= 1e-12],
               fit={side:{k:_fit_layer(rows,side) for k,rows in by.items()}
                    for side in ("12","21")})
    return out


def _temp_sample(bank, layer, zf, zl, zh):
    """Optional second CAL pass only for the P/Q no-donor extension."""
    z = torch.stack((zf,zl,zh)).sort(dim=-1,descending=True).values
    bank.setdefault(str(layer), []).append((z-z[:,:,:1]).cpu())


def fit_temperatures(bank, calib):
    """KL(sorted BF || sorted candidate at beta), independently for 12 and 21.

    Preserve the untempered partition mass, with the same CAL bias as T.
    Optimize only the visual conditional. Each head contributes equally.
    Derivative of the mean KL is monotone. A flat optimum uses beta=1.
    """
    if not calib["cal"]:
        raise ValueError("temperatures need CAL")
    result = {}
    for i, side in enumerate(("12","21"), start=1):
        by = result[side] = {}
        for key, base in calib["fit"][side].items():
            data = bank.get(key, [])
            pairs = []
            n = 0
            for block in data:
                a = block[i]
                ok = a[:,0] != a[:,-1]
                n += int(ok.sum())
                if ok.any():
                    pairs.append((a[ok],block[0,ok].softmax(-1)))
            def derivative(beta):
                return math.fsum(float(_dot(x,(beta*x).softmax(-1)-target).sum())
                                 for x,target in pairs)
            if not n or derivative(1.) == 0.:
                beta = 1.
            elif derivative(.5) >= 0.:
                beta = .5
            elif derivative(2.) <= 0.:
                beta = 2.
            else:
                left, right = .5,2.
                for _ in range(55):
                    mid = .5*(left+right)
                    if derivative(mid) > 0.:
                        right = mid
                    else:
                        left = mid
                beta = .5*(left+right)
            counts = base["counts"]["bias"]
            by[key] = dict(beta=beta,bias=base["T"]["bias"],n=n,
                           skipped=counts["n"]+counts["skipped"]-n)
    return result
