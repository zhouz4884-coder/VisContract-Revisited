"""Offline R16 attention and output diagnostics after the paired run is frozen.

python -B src/diagscore16.py INPUT_DIR {dev,xfer} RUN_DIR [--output NEW_DIR]

Only diag_summary.json contains aggregates. The private arrays retain table
identities and worst cycles in original query order. No model imports.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from score16 import (Panel, CORE, STRONG, DEEP, read_input, layout, read_observations,
                     digest, dump, bundle, require, paired, transitions)
from _stat_core import CYCLES, PERMS, NEAR, distribution
from evalpred16 import bd, signs
import numpy as np


BACKGROUNDS = ("N", "W0", "Kswap")
QUANTILES = [0, .05, .25, .50, .75, .95, 1]
TOL = 1.e-10


def cycle_basis():
    """Rows index all simple cycles, then all nonidentity permutations."""
    out = []
    for p in CYCLES:
        m = np.zeros((4, 4))
        m[p, p] = 1
        m[p, p[1:] + p[:1]] = -1
        out.append(m)
    for p in PERMS[1:]:
        m = np.eye(4) - np.eye(4)[p]
        out.append(m)
    return np.ascontiguousarray(np.asarray(out).reshape(-1,16).T)


BASIS = cycle_basis()
LENGTHS = (BASIS > 0).sum(0)


def strict_gap(z):
    diff = np.diagonal(z, axis1=-2, axis2=-1)[..., None] - z
    diff[..., np.arange(4), np.arange(4)] = np.inf
    return diff.min((-2,-1))


def margins(z):
    # Sum before dividing to retain exact ties for representable integer/BF16 scores.
    costs = (z.reshape(*z.shape[:-2],16) @ BASIS) / LENGTHS
    gamma = costs[..., :20].min(-1)
    err = np.abs(gamma - costs[..., 20:].min(-1))
    require((err <= TOL * (1 + np.abs(gamma))).all(), "permutation gap mismatch")
    return strict_gap(z), gamma, costs[..., :20].argmin(-1).astype(np.uint8), float(err.max())


def states(m, gamma):
    return np.where(m > 0, 0, np.where(gamma > 0, 1, 2)).astype(np.uint8)


def compact(x, axis):
    """Aggregate tensor slices without materializing individual records in JSON."""
    return dict(mean=x.mean(axis).tolist(), positive=(x>0).sum(axis).tolist(),
                negative=(x<0).sum(axis).tolist(), zero=(x==0).sum(axis).tolist(),
                near=(np.abs(x)<=NEAR).sum(axis).tolist(),
                quantiles=np.quantile(x, QUANTILES, axis=axis).tolist())


def route_key(item):
    # Equivalent to render16.route for the verified input manifest.
    return tuple("".join(r.split()[1] for r in item[f].splitlines()) for f in ("first","second"))


def softmax(x):
    y = np.exp(x-x.max(-1, keepdims=True))
    return y/y.sum(-1, keepdims=True)


def maxabs(x):
    return float(np.max(np.abs(x)))


def quartet(L, W, order, fq, fr, layer, diagnostics):
    """Input now in scorer order, physical code columns, with no truth reordering yet."""
    require(L.ndim == 5 and L.shape == W.shape and L.shape[::2] == (4,4,4)
            and np.isfinite(L).all() and (L > -1.e8).all() and np.isfinite(W).all()
            and (W >= 0).all() and (W.sum(-1) <= 1.005).all(), "invalid/invisible attention")
    z = L.astype(np.float64).transpose(0,1,3,2,4)
    w = W.astype(np.float64).transpose(0,1,3,2,4)
    center = z - z.mean(-2,keepdims=True)
    idx = order[:,None,None,None,:]
    aligned = np.take_along_axis(z, idx, axis=-1)
    shifted = np.take_along_axis(center, idx, axis=-1)
    m, gamma, worst, err = margins(aligned)
    shifted_gamma = ((shifted.reshape(*m.shape,16) @ BASIS[:, :20])/LENGTHS[:20]).min(-1)
    c4err = maxabs(shifted_gamma-gamma)
    require(c4err <= TOL, "C4 changed a cycle margin")
    sd = aligned.std(-1,keepdims=True)
    standard = np.divide(aligned-aligned.mean(-1,keepdims=True),sd,
                         out=np.zeros_like(aligned),where=sd>0)
    sm, sg, _, serr = margins(standard)
    mass = w.sum(-1)
    centered_mass = softmax(center) * mass[...,None]
    c4_pair_mass = centered_mass[..., fq, :][..., fr].sum(-1)
    pair = z[..., fq, :][..., fr]
    ell = pair[...,0]-pair[...,1]
    b, d = ell.mean(-1), (ell[...,0]-ell[...,1])/2
    beta = (z[...,fr[0]]-z[...,fr[1]]).mean(-1)
    pair_mass = w[..., fq, :][..., fr].sum(-1)
    local = lambda a: (np.tanh((a+d)/2)-np.tanh((a-d)/2))/2
    D, Dc = local(b), local(b-beta)
    # Verify selected-reader extraction, mass, and conditional changes independently.
    expected = dict(b=b,d=d,beta=beta,b_C4=b-beta,D_N=D,D_A=D,D_G=np.tanh(d/2),D_C4=Dc,
                    M=pair_mass.swapaxes(-1,-2), M_C4=c4_pair_mass.swapaxes(-1,-2),
                    M4=mass.swapaxes(-1,-2))
    recompute = {}
    for name,x in expected.items():
        saved = np.asarray([r[name] for r in diagnostics])
        require(saved.shape == x[:,layer].shape, f"{name} shape mismatch")
        delta = maxabs(saved-x[:,layer])
        require(delta <= TOL, f"{name} selected layer replay error {delta}")
        recompute[name] = delta
    arrays = dict(m=m, gamma=gamma, worst=worst, m_C4=strict_gap(shifted),
                  std_m=sm, std_gamma=sg, d=d, b=b, beta=beta, D_N=D, D_C4=Dc,
                  M4=mass.mean(-1), M=pair_mass.mean(-1), M_C4=c4_pair_mass.mean(-1))
    return arrays, dict(permutation=max(err,serr), C4_cycle=c4err, **recompute)


def geometry(directory, items, panel, records, layer, deep):
    series, masks, maxima = defaultdict(lambda:defaultdict(list)), defaultdict(list), defaultdict(float)
    hashes = hashlib.sha256()
    mapping = panel.order.argsort(1)[np.arange(len(panel.keys))[:,None],panel.y]
    dims = set()
    for start in range(0,len(panel.keys),4):
        keys = panel.keys[start:start+4]
        x = items[keys[0]]
        fr, fq = x["focus_rows"], x["focus_questions"]
        name = x["parent"]+"_"+x["vocab"]+".npz"
        path = directory / "geo_all" / name
        if not path.is_file():
            path = directory / "geo" / name
        hashes.update(bytes.fromhex(digest(path)))
        with np.load(path,allow_pickle=False) as store:
            ids = store["ids"].tolist()
            require(ids == sorted(keys,key=lambda k:route_key(items[k])), "bad geometry routing")
            reorder = [ids.index(k) for k in keys]
            for arm in BACKGROUNDS:
                have = (arm+"_L" in store.files, arm+"_W" in store.files)
                require(have[0] == have[1], "unpaired geometry")
                if not have[0]:
                    require(arm != "N","missing N geometry")
                    continue
                require(arm == "N" or set(keys) <= deep, "unplanned deep geometry")
                L = store[arm+"_L"][reorder]
                W = store[arm+"_W"][reorder]
                dims.add(L.shape)
                diags = [records[k]["arms"][arm] for k in keys]
                arrays, checks = quartet(L,W,mapping[start:start+4],fq,fr,layer,diags)
                for field, val in checks.items():
                    maxima[field] = max(maxima[field],val)
                for key, value in arrays.items():
                    series[arm][key].append(value)
                masks[arm].extend(range(start,start+4))
    require(len(dims) == 1, "inconsistent layer or head dimensions")
    out = {}
    for arm, data in series.items():
        ix = np.asarray(masks[arm])
        require(arm == "N" or {panel.keys[i] for i in ix} == deep, "partial deep layer coverage")
        out[arm] = (ix, {k: np.concatenate(v) for k,v in data.items()})
    return out, dict(max_abs_replay=dict(maxima), files_sha256=hashes.hexdigest())


def layer_summary(a, signs_y, by_pos):
    m, g, d = a["m"], a["gamma"], a["d"]
    s = states(m,g)
    t = states(a["m_C4"],g)
    signed = d * signs_y[:,None,None]
    def summary(name):
        x = a[name]
        return dict(all=distribution(x), per_layer=compact(x,(0,2)), per_head=compact(x,0))
    def trace(z):
        # A head index in two adjacent layers need not represent the same computation.
        return [transitions(z[:,i],z[:,i+1],3) for i in range(z.shape[1]-1)]
    by_pair = {k:dict(n_cells=int(sel.sum()), m=distribution(m[sel]), gamma=distribution(g[sel]),
                      m_to_C4=transitions(s[sel],t[sel],3),
                      gamma_positive_by_layer=(g[sel]>0).sum((0,2)).tolist()) for k,sel in by_pos.items()}
    d4 = d.reshape(-1,4,*d.shape[1:])
    components = {label:distribution((d4*np.array(pattern)[None,:,None,None]).mean(1))
                  for label,pattern in dict(R=[1,1,1,1], T=[1,-1,-1,1],
                                            A_s=[1,1,-1,-1], A_t=[1,-1,1,-1]).items()}
    return dict(shape=list(m.shape),m=summary("m"), gamma=summary("gamma"),
                std_gamma=distribution(a["std_gamma"]),std_m=distribution(a["std_m"]),
                worst_counts=np.bincount(a["worst"].ravel(),minlength=20).tolist(),
                state_per_head=[(s==i).sum(0).tolist() for i in range(3)],
                m_to_C4=transitions(s,t,3), adjacent_states=trace(s), by_position=by_pair,
                signed_d_per_layer=compact(signed,(0,2)), four_cells=components,
                mean_four_mass_by_layer=a["M4"].mean((0,2)).tolist(),
                mean_pair_mass_change_C4_by_layer=(a["M_C4"]-a["M"]).mean((0,2)).tolist())


def layer_changes(before,after,ix,y):
    src = states(before["m"][ix],before["gamma"][ix])
    dest = states(after["m"],after["gamma"])
    p, q = before["d"][ix]*y[:,None,None],after["d"]*y[:,None,None]
    return dict(all=transitions(src,dest,3),
                by_layer=[transitions(src[:,i],dest[:,i],3) for i in range(src.shape[1])],
                gamma=distribution(after["gamma"]-before["gamma"][ix]),
                signed_d=distribution(q-p), flips_per_head=(p*q<0).sum(0).tolist(),
                to_donor_per_head=((p>0)&(q<0)).sum(0).tolist())


def counts(a):
    return int(np.count_nonzero(a))


def selected_checks(info):
    b,d,beta = (info[k] for k in ("b","d","beta"))
    change = np.abs(info["D_C4"])-np.abs(info["D_N"])
    discriminant = beta*(2*b-beta)
    nonzero = d != 0
    material = nonzero & (np.abs(change)>TOL)
    require(not ((np.sign(change)!=np.sign(discriminant)) & material).any(),
            "C4 conditional-direction violation")
    require(maxabs(info["D_A"]-info["D_N"])<=TOL and maxabs(info["D_G"]-np.tanh(d/2))<=TOL,
            "A/G conditional violation")
    fields = ("b","d","b_C4","beta","D_N","D_A","D_G","D_C4","M","M4","M_C4","lam","coeff")
    out = dict(statistics={k:distribution(info[k]) for k in fields},
               pair_mass_change=distribution(info["M_C4"]-info["M"]),
               pair_mass_abs_change=distribution(np.abs(info["M_C4"]-info["M"])),
               gap_change=distribution(change), G_gap_change=distribution(
                   np.abs(info["D_G"])-np.abs(info["D_N"])),
               C4_direction=dict(head_cells=d.size, zero_d=counts(~nonzero),
                     predicted_increase=counts(nonzero & (discriminant>0)),
                     predicted_decrease=counts(nonzero & (discriminant<0)),
                     predicted_equal=counts(nonzero & (discriminant==0)),
                     increase=counts(change>TOL), decrease=counts(change < -TOL),
                     within_tolerance=counts(abs(change)<=TOL),
                     unresolved_nonzero=counts(nonzero & (discriminant!=0) & ~material)),
               zero_mass=counts(info["zero_mass"]), r_norm=distribution(info["r_norm"]))
    if "sum_head_norm" in info:
        denom = info["sum_head_norm"]
        ok = denom>0
        out["projection"] = dict(n=denom.size,undefined=counts(~ok),
            sum_norm=distribution(denom),norm_sum=distribution(info["r_norm"]),
            ratio=distribution(info["r_norm"][ok]/denom[ok]))
    keys = [k for k in info if k.endswith("_err") or k in
            ("projection_roundoff","projected_opposite","invalid","native_excess")]
    out["max_abs"] = {k:maxabs(info[k]) for k in keys}
    for name in ("algebra_err","cross_err","qk_identity_err","hlh_err"):
        require(out["max_abs"][name]<=TOL,"algebra check failed")
    for name in ("invalid","native_excess","qk_native_err"):
        require(out["max_abs"][name]==0,"native attention replay failed")
    return out


def follow(a,b,mask):
    return dict(n_cells=counts(mask), short=paired(a["fg"][mask],b["fg"][mask]),
                donor=paired(a["fd"][mask],b["fd"][mask]),
                recipient_to_donor=counts(a["fg"][mask] & b["fd"][mask]),
                donor_to_recipient=counts(a["fd"][mask] & b["fg"][mask]),
                control=paired(a["control"][mask],b["control"][mask]),
                delta_d=distribution((b["d"]-a["d"])[mask]))


def path(before,after):
    a,b=before["signed_d"],after["signed_d"]
    return {k:follow(before,after,ix) for k,ix in {
        "all":np.ones_like(a,dtype=bool),"flip":a*b<0,"no_flip":a*b>=0,
        "to_donor":(a>0)&(b<0),"from_donor":(a<0)&(b>0)}.items()}


def head_to_output(before, after, p, q, y):
    """Each column counts tables for ONE head, never a pooled sample size."""
    towards = (p*y[:,None]>0)&(q*y[:,None]<0)
    reverse = (p*y[:,None]<0)&(q*y[:,None]>0)
    end = (before["signed_d"]>0)&(after["signed_d"]<0)
    delta = (after["d"]-before["d"])[:,None]
    change = q-p
    gain = (~before["fd"] & after["fd"]).sum(1)
    loss = (before["fd"] & ~after["fd"]).sum(1)
    direct = (before["fg"] & after["fd"]).sum(1)
    return dict(by_head=dict(n_cells=len(p), to_donor=towards.sum(0).tolist(),
        from_donor=reverse.sum(0).tolist(), end_to_donor=(towards & end[:,None]).sum(0).tolist(),
        output_delta_concordant=(change*delta>0).sum(0).tolist(),
        output_delta_opposite=(change*delta<0).sum(0).tolist(),
        output_delta_ties=(change*delta==0).sum(0).tolist(),
        donor_hits_gained_on_to_donor=(towards.T @ gain).tolist(),
        donor_hits_lost_on_to_donor=(towards.T @ loss).tolist(),
        recipient_to_donor_on_to_donor=(towards.T @ direct).tolist()),
        output=path(before,after), head_fraction_to_donor=distribution(towards.mean(1)))


def qk(info,panel,background):
    d = info["qk_d"]
    require(d.ndim==4 and d.shape[-2:]==(2,2), "invalid crossed scores")
    live = info["qk_real_d"]
    ref = info["d"]
    mirror = np.arange(len(ref)) ^ 2
    require(maxabs(live[...,0,0]-ref)<=TOL and maxabs(live[...,1,1]-ref[mirror])<=TOL,
            "QK native/mirror identity failure")
    u,v,w,x = (d[...,i,j] for i,j in ((0,0),(1,0),(0,1),(1,1)))
    interaction = x-v-w+u
    out = dict(raw_d={label:distribution(z) for label,z in
               dict(d00=u,d10=v,d01=w,d11=x,Q=v-u,K=w-u,joint=x-u,
                    interaction=interaction,mean=(u+v+w+x)/4,
                    Q_contrast=(v+x-u-w)/4,K_contrast=(w+x-u-v)/4,
                    QK_contrast=interaction/4).items()}, rounding=distribution(live-d),
               flips=dict(Q_only=counts((v*u<0)&(w*u>=0)),K_only=counts((w*u<0)&(v*u>=0)),
                          both_singly=counts((v*u<0)&(w*u<0)),
                          only_joint=counts((x*u<0)&(v*u>=0)&(w*u>=0))))
    if background=="N":
        for arm,i,j in (("Qonly",1,0),("Konly",0,1),("QK",1,1)):
            if arm in panel.arms:
                out[arm] = head_to_output(panel.arms["N"],panel.arms[arm],
                                           ref,live[...,i,j],panel.sign)
    return out


def predictions(directory,panel,records,archive):
    path = directory/"predictions.lock.jsonl"
    if not path.is_file():
        return dict(available=False)
    sha = digest(path)
    src = {}
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            k = rec["id"]
            require(k in records and k not in src,"unknown/duplicate prediction")
            for field in ("model","modality","run_id","layer","input_sha","cand"):
                if field in rec:
                    require(rec[field]==records[k][field], "wrong prediction metadata")
            src[k] = rec
    require(digest(path)==sha,"prediction lock changed during read")
    if not src:
        return dict(available=False)
    ix = np.asarray([i for i,k in enumerate(panel.keys) if k in src])
    keys = [panel.keys[i] for i in ix]
    require(len(ix)%8 == 0 and np.array_equal(ix.reshape(-1,8)%8,
            np.tile(np.arange(8),(len(ix)//8,1))), "unpaired predictions")
    observed = panel.arms
    f0 = np.asarray([src[k]["physical_N"] for k in keys],float)
    require(np.allclose(observed["N"]["ell"][ix],f0,rtol=2e-7,atol=1.e-7),
            "physical coordinates differ")
    target = bd((observed["G"]["ell"]-observed["A"]["ell"])[ix])
    predicted = {}
    for name in ("vjp","actual_vjp"):
        rows = [src[k]["pred"].get(name) for k in keys]
        if name=="actual_vjp" and not any(rows):
            continue
        require(all(rows), "missing predictor")
        d = np.asarray([[r["A"],r["G"]] for r in rows],float)
        predicted[name] = bd(d[:,1]-d[:,0])
    linear = [records[k]["arms"]["N"].get("linearGA") for k in keys]
    if any(linear):
        require(all(linear),"partial projected response")
        predicted["linearGA"] = bd(np.asarray(linear,float))
    archive["forecast_index"] = ix
    archive["observed_GA_bd"] = target
    out = dict(available=True,sha256=sha,n_cells=len(ix))
    for name,y in predicted.items():
        archive[name+"_GA_bd"] = y
        out[name] = {field:dict(prediction=distribution(y[:,j]),
                        actual=distribution(target[:,j]),mae=distribution(abs(y[:,j]-target[:,j])),
                        signs=signs(y[:,j],target[:,j])) for j,field in enumerate(("b","d"))}
        if name!="vjp":
            out[name]["abs_diff_from_vjp"] = distribution(abs(y-predicted["vjp"]))
    return out


def read_diagnostics(path,items,group):
    records, layers, variants = {},set(),set()
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            k = rec["id"]
            require(k in items and k not in records, "unknown/duplicate diagnostics")
            require(tuple(rec[x] for x in ("model","modality","run_id"))==group,
                    "mixed observation and diagnostic runs")
            require(all(rec[q]==items[k][q] for q in ("parent","vocab","focus_rows","focus_questions")),
                    "wrong diagnostic route")
            require("N" in rec["arms"], "missing native diagnostics")
            records[k] = rec
            layers.add(rec["layer"])
            variants.add(rec["variant"])
    require(set(records)==set(items) and len(layers)==1 and len(variants)==1,
            "incomplete diagnostics or mixed layers/templates")
    return records,layers.pop(),variants.pop()


def metadata(records,keys):
    source = [records[k] for k in keys]
    positions = np.asarray([r["positions"]["code"] for r in source])
    require(positions.shape==(len(keys),4) and (np.diff(positions,axis=1)>0).all(),
            "bad slot ordering")
    starts,ends = np.asarray([r["positions"]["v"] for r in source]).T
    require(((positions[:,0]>=starts)&(positions[:,-1]<ends)).all(),"code outside second table")
    nums = defaultdict(list)
    # Each quartet repeats the same metadata for all four cells.
    for i in range(0,len(source),4):
        block=source[i:i+4]
        require(all(r["numerics"]==block[0]["numerics"] and
                    r["positions"]==block[0]["positions"] for r in block),
                "inconsistent quartet metadata")
        for k,v in block[0]["numerics"].items():
            nums[k].extend(np.atleast_1d(v).tolist())
    return dict(positions_by_row=[distribution(positions[:,i]) for i in range(4)],
                spacing=distribution(np.diff(positions,axis=1)),
                numerical={k:distribution(v) for k,v in nums.items()}),positions


def properties(records,panel,arm):
    seq = [records[k]["arms"][arm] for k in panel.keys]
    result = {}
    for field in sorted(set.intersection(*(set(r) for r in seq))):
        x = np.asarray([r[field] for r in seq])
        require(x.dtype.kind in "fibu" and np.isfinite(x).all(), "nonfinite diagnostic")
        result[field] = x
    return result


def run(root, split, directory, *, output=None):
    items, truth = read_input(root,split)
    keys,parents,strata,selected = layout(items,truth)
    deep_keys = [keys[i*8+j] for i in selected for j in range(8)]
    deep_set = set(deep_keys)
    obs,diag = directory/"observations.jsonl",directory/"diagnostics.jsonl"
    identities = {p.name:digest(p) for p in (obs,diag)}
    group,rows,_ = read_observations(obs,items,deep_set,split)
    records,layer,variant = read_diagnostics(diag,items,group)
    full = Panel(keys,parents,strata,items,truth,rows,CORE+STRONG)
    deep = Panel(deep_keys,[parents[i] for i in selected],[strata[i] for i in selected],
                 items,truth,rows,CORE+STRONG+DEEP)
    metadata_summary,positions = metadata(records,keys)
    archive = dict(ids=np.asarray(keys), layer=np.array(layer),positions=positions,
                   physical_order=full.order, query_truth=full.y, focus_questions=full.i,
                   cycles=np.asarray([list(c)+[-1]*(4-len(c)) for c in CYCLES],np.int8))
    geo,validation = geometry(directory,items,full,records,layer,deep_set)
    result = dict(group=group, variant=variant, split=split, n_parents=len(parents),
                  n_cells=len(keys), layer=layer, source_sha256=identities, validation=validation,
                  metadata=metadata_summary, layers={}, layer_changes={}, selected={},
                  definitions=dict(
                    axes="Head matrices are [layer,head], layer summaries pool cells and heads. "
                         "Quantiles have a leading probability axis. All layers and heads zero-based.",
                    quantiles=QUANTILES,near_abs=NEAR,identity_atol=TOL,
                    states=["m>0","m<=0<Gamma","Gamma<=0"],
                    transitions="Rows before, columns after. Adjacent depths use matching head indices "
                                "only as a descriptive coordinate. Head identities can differ.",
                    position="Physical row pair followed by control swap indicator. All indices zero-based.",
                    four_cells="R,T,A_s,A_t use scorer signs, not the order of stored arrays.",
                    qk="d_uv uses receiver/donor Q (u) and K (v); identity on FP64 dots. "
                       "Output comparisons use realized logits. Single readers differ from whole-cache swaps.",
                    signs="Raw and thresholded confusion order [-1,0,+1], forecast rows and actual columns.",
                    path="Strict two-cycle reversal. To donor means y*d positive before and negative after. "
                         "Short and donor counts include both focal questions with proper stop.",
                    controls="control=correct nonfocal answers. Each head column counts matched cells. "
                             "No independent sampling assumption about heads, layers or questions.",
                    prediction="Selected-layer linearGA uses ideal projected opposites. actual_vjp uses "
                               "rounded A/G displacements. Scores remain physical, before truth alignment. "
                               "See prediction.json for paired uncertainty and predeclared baselines."))
    for arm,(ix,data) in geo.items():
        pos = {k:v[ix] for k,v in full.by_pos.items()}
        result["layers"][arm] = layer_summary(data,full.sign[ix],pos)
        archive[arm+"_index"] = ix
        archive.update({arm+"_"+k:v for k,v in data.items()})
        if arm!="N":
            result["layer_changes"]["N_to_"+arm] = layer_changes(geo["N"][1],data,ix,full.sign[ix])
    result["missing_geometry"] = [name for name in BACKGROUNDS if name not in geo]
    result["endpoints"] = {arm:path(full.arms["N"],full.arms[arm]) for arm in
                           ("W0","Kswap","Vswap","C4") if arm in full.arms}
    result["endpoints"]["G_minus_A"] = path(full.arms["A"],full.arms["G"])
    result["prediction"] = predictions(directory,full,records,archive)
    native_deep = properties(records,deep,"N")
    for arm in BACKGROUNDS:
        panel = full if arm=="N" else deep
        seen = {k for k,v in records.items() if arm in v["arms"]}
        if not seen:
            require(arm not in geo, "missing diagnostic background")
            continue
        require(seen==set(panel.keys),"partial selected layer diagnostics")
        info = properties(records,panel,arm)
        report = selected_checks(info)
        report["qk"] = qk(info,panel,arm)
        ref = panel.arms[arm]
        prefix = "" if arm=="N" else arm
        if prefix+"A" in panel.arms and prefix+"G" in panel.arms:
            a,g = panel.arms[prefix+"A"],panel.arms[prefix+"G"]
            report["readout"] = path(a,g)
            report["readout"]["aligned_change"] = distribution(np.sign(ref["d"])*(g["d"]-a["d"]))
            report["readout"]["head_gap_sign"] = signs((info["D_G"]-info["D_N"]).mean(1),
                                                       g["d"]-a["d"])
        if arm!="N":
            report["native_to_background"] = head_to_output(deep.arms["N"],ref,
                                                  native_deep["d"],info["d"],deep.sign)
        elif "C4" in full.arms:
            c4 = full.arms["C4"]
            report["C4_output"] = dict(conditional_only=signs(
                (info["D_C4"]-info["D_N"]).mean(1), c4["d"]-ref["d"]),
                pair_mass_delta=distribution(info["M_C4"]-info["M"]))
        result["selected"][arm] = report
    if {"Qonly","Konly","QK"}<=deep.arms.keys():
        result["deep_qk"] = qk(native_deep,deep,"N")
        result["deep_qk"]["output_interaction"] = distribution(deep.arms["QK"]["d"]
            - deep.arms["Qonly"]["d"] - deep.arms["Konly"]["d"] + deep.arms["N"]["d"])
    require(all(digest(directory/k)==v for k,v in identities.items()),"diagnostic inputs changed")
    dest = output or directory
    private = dest/"private_statistics"
    private.mkdir(parents=True,exist_ok=True)
    bundle(private/"head_geometry.npz",archive)
    dump(dest/"diag_summary.json",result)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("dev","xfer"))
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path)
    args=p.parse_args()
    res=run(args.root,args.split,args.directory,output=args.output)
    print(json.dumps(dict(layer=res["layer"],parents=res["n_parents"],
                          geometry=list(res["layers"]), checks=res["validation"]),allow_nan=False))
