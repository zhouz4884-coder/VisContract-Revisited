"""CPU audit from anonymous parent contrasts. No GPU, original answers or private files."""
import os,sys,json,hashlib,functools,csv,argparse
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'src'))
import tables17 as design
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def eq(a,b):
    if a is None or b is None:assert a is b,(a,b)
    else:np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
def order_locks():
    master=read(HERE/'formal/lock.json')
    later=read(HERE/'formal/lock_L.json')
    assert later['parent']==sha(HERE/'formal/lock.json')
    assert all(master[k]==later[k] for k in ('rules','files','material','panels'))
    for f,h in master['files'].items():assert sha(HERE/f)==h,f
    return master,later

@functools.lru_cache(maxsize=8)
def bootstrap(n):
    # Reconstruct draws using a direct indexed resampling, independent of stats17.
    return np.random.default_rng(170113).integers(n,size=(50000,n))
def interval(a,d=None):
    idx=bootstrap(len(a))
    sm=a[idx].mean(1)
    if d is not None:
        den=d[idx].mean(1);ok=den>0
        sm=sm[ok]/den[ok]
    if not len(sm):return None
    return np.quantile(sm,[.025,.975]).tolist()
def by_group(a,g):
    return np.bincount(g,weights=a)/np.bincount(g)
def audit(folder,heads=False):
    rep=read(folder/('heads.json' if heads else 'summary.json'))
    obj=read(folder/('heads_parents.json' if heads else 'contrasts.json'))
    g=np.asarray(obj.get('clusters',range(rep['n_parents'])))
    assert np.bincount(g).min()>0
    cols=obj['metrics']
    den=obj.get('conditional_denominators',{})
    checks=0
    checkkeys=set("""00.acc 11.A 10.A_focus 11-01.A_focus interaction.A_focus interaction.A_logit_focus 11.p_break
      11.p_break_cond 11.donor_path_both 11.J 11.cube_joint fix.selective full.A full_repair-full_ctrl.path_both
      V.A 11.offset_delta nonself.A_focus 11.donor_src_F 11.donor_src_R 11.donor_src_net
      10-block.A_focus induce-induce_ctrl.A_focus joint.strict_both target.A_fixed target.A_live
      all.joint_both one.joint_both head.joint_both head.strict_both head.strict_wrong_unchanged_both
      all_in-00.A 11-all_out.A one_in-01.A_focus 11-one_out.A_focus head_in-01.A_focus 11-head_out.A_focus""".split())
    for key,col in cols.items():
        v=rep['metrics'][key]
        x=np.asarray(col,dtype=float)
        assert len(x)==len(g)
        d=None
        if key in den:
            y=np.asarray(den[key])
            assert np.array_equal(np.isnan(x),y==0)
            num=np.rint(y*np.nan_to_num(x))
            assert int(num.sum())==v['num'] and int(y.sum())==v['den']
            a,d=by_group(num,g),by_group(y,g)
        elif np.isnan(x).any():
            assert heads
            a,d=np.nan_to_num(x),np.isfinite(x).astype(float)
        else:
            a=by_group(x,g)
            if 'num' in v and not heads:
                eq(v['num']/v['den'],x.mean())
        mu=float(a.mean()) if d is None else (float(a.sum()/d.sum()) if d.sum() else None)
        if mu is None or v['mean'] is None:assert mu is v['mean']
        else:assert abs(mu-v['mean'])<1e-9,(folder,key,mu,v)
        if key in checkkeys:
            eq(interval(a,d),v["ci95"]);checks+=1
    if not heads and "11.A_wrong_3" in cols:
        val=lambda k:np.array(cols[k])
        eq(val("11.A"),val("11.pred")-.5*val("11.other_donor"))
        eq(val("11.A"),np.mean([val("11.A_wrong_"+str(i)) for i in (3,4,5)],0))
        eq(val("11.A"),np.mean([val("11.A_pair_"+i) for i in ('01','02','12')],0))
        eq(val("11.A_focus"),val("11.focus_on")-val("11.focus_off"))
        eq(val("11.p_break_net"),val("11.p_break")-val("11.p_break_alt"))
        if "interaction.A_focus" in cols:
            eq(val("interaction.A_focus"),val("11.A_focus")-val("01.A_focus")-val("10.A_focus")+val("00.A_focus"))
    return len(cols),checks
def stratified(folder):
    x=read(folder/'contrasts.json')['metrics']
    parents=sorted(design.plan(170114,48)+design.plan(170116,48),key=lambda r:r['pid'])
    starts=np.array([r['rows'][0] for r in parents])
    assert list(np.bincount(starts))==[24]*4
    for start in range(4):
        for k in ['00.acc','11.A','11.A_pair_01','11.A_pair_02','11.A_pair_12','11.acc','11.p_break','11.donor_path_both','fix.selective','10.A_focus','11-01.A_focus','interaction.A_focus']:
            z=np.array(x[k])[starts==start]
            yield dict(model=folder.parent.name,start=start+1,key=k,n=24,mean=z.mean(),low=interval(z)[0],high=interval(z)[1])

def check_resolution(root,mode):
    folder=root/('resolution_'+mode)
    rep=read(folder/'summary.json')
    ref=read(root/mode/'contrasts.json')['metrics']
    x=read(folder/'contrasts.json')
    groups=np.asarray(x['start'])
    assert rep['source']==sha(HERE/'src/resolution.py')
    means=x['metrics']
    for key,name in [('A','11.A'),('predicted','11.pred'),('competitor','11.other_donor')]:
        z=np.array(means[key])
        if key=='competitor':z-=np.array(means['predicted'])
        if name in ref:eq(z,ref[name])
    if mode=='pulse':
        eq(means['specified.same_and_restored'],ref['all.joint_both'])
        eq(means['specified'],ref['all.break_both'])
    else:eq(means['selectivity'],ref['fix.selective'])
    for k in range(5):
        m=groups==k if k else groups>0
        r=rep['groups'][str(k)]
        assert r['n']==m.sum()
        for key,col in means.items():
            num=np.asarray(col,dtype=float)[m]
            v=r['metrics'][key]
            den=None
            if key in x['conditional_denominators']:
                den=np.asarray(x['conditional_denominators'][key],dtype=float)[m]
                num=np.rint(np.nan_to_num(num)*den)
                assert int(num.sum())==v['num'] and int(den.sum())==v['den']
            mu=(num.mean() if den is None else (num.sum()/den.sum() if den.sum() else None))
            eq(mu,v['mean'])
            if 'num' in v and den is None:
                eq(v['num']/v['den'],mu)
            if key in ('A','precision_among_three','unpredicted.restored_cond','unpredicted.both_cond','valid.same_and_restored'):
                eq(interval(num,den),v['ci95'])
        z=r['metrics']
        c=z['competitor']['mean']
        eq(z['A']['mean'],c*(3*(z['precision_among_three']['mean'] or 0)-1)/2)


def location_scores(root):
    # Both sources correct | exact reproduction of a wrong candidate | reversal to truth.
    a=read(root/'resolution_pulse/contrasts.json')
    y=a['metrics']
    labelled=np.array(y['specified.same_and_restored'])
    other=np.array(y['alternative.same_and_restored'])
    all_valid=np.array(y['valid.same_and_restored'])
    errors=np.array(y['valid'])
    starts=np.asarray(a['start'])
    for j in range(5):
        take=(starts==j) if j else (starts>0)
        for key,v,w in [('exact_reversal',all_valid,None),
                        ('exact_reversal_given_error',all_valid,errors),
                        ('directional_reversal',labelled-.5*other,None)]:
            z=v[take];d=None if w is None else w[take]
            avg=z.mean() if d is None else z.sum()/d.sum()
            ci=interval(z,d)
            yield dict(model=root.name,start=j,estimand=key,n=len(z),mean=avg,low=ci[0],high=ci[1])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--strata',type=Path,help='Export exploratory strata as CSV')
    parser.add_argument('--location',type=Path,help='Export both-source temporal diagnostic')
    args=parser.parse_args()
    q,l=order_locks()
    a=HERE/'formal/pulse.json'
    assert read(a)['code']==sha(HERE/'src/pulse.py')
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        assert design.create(Path(tmp)/'design')==q['material']
    assert read(HERE/'formal/format.json')['script']==sha(HERE/'src/format_check.py')
    for p in ('letter','natural'):
        receipt=read(HERE/f'formal/format_{p}.json')
        assert receipt['lock']==sha(HERE/'formal/format.json') and receipt['n']==8*receipt['repeats']
    inputs=HERE/'results'
    rows=[];nreg=checked=nb=variants=reruns=0
    for t in 'QEL':
        rel='formal/lock_L.json' if t=='L' else 'formal/lock.json'
        lock=l if t=='L' else q
        seal=HERE/f'formal/{t}.sealed'
        panels=read(seal)['panels']
        assert set(panels)==set(lock['panels'])-({'image','blank'} if t=='L' else set())
        for p in panels+['nonself','pulse']+(['format_letter','format_natural'] if t=='L'else []):
            folder=inputs/t/p
            sm=read(folder/'summary.json')
            if p in panels:
                nreg+=1
                spec=lock['panels'][p]
                h=read(folder/'audit.json')
                assert h['lock']==sha(HERE/rel) and h['pred']==spec['prediction']
                assert h['n']==spec['n']==sm['n_parents'] and h['arms']==spec['arms']
                assert read(folder/'sealed.json')['receipt']==sha(seal)
                assert h['replay_parents']*8==h['n'] and h['same_source_peak']==0
                assert lock['at']<h['first']<=h['time']<=read(seal)['time']
                variants+=h['recorded_variants'];reruns+=3*h['rerun']
            for head in ([False,True] if (folder/'heads.json').exists() else [False]):
                n,m=audit(folder,head);checked+=n;nb+=m
            if p=='letter':
                v=sm['metrics']['11.A']
                print(t,'11.A %6.2f [%6.2f, %6.2f] pp' % tuple(100*w for w in [v['mean']]+v['ci95']))
                rows.extend(stratified(folder))
        for sub in ('letter','pulse'):check_resolution(inputs/t,sub)
        pulse=read(HERE/f'formal/pulse_{t}.json')
        assert pulse['first']>read(a)['at'] and pulse['lock']==sha(a)
        assert pulse['native_checks']==15552 and len(pulse['repeats'])==6
        assert read(HERE/f'formal/strength_{t}.json')['code']==sha(HERE/'src/strength.py')
        assert read(inputs/t/'anchor.json')['sha']==sha(HERE/'src/original.py')
        deep=read(inputs/t/'deep/contrasts.json')['metrics']
        pulse=read(inputs/t/'pulse/contrasts.json')['metrics']
        for k in ['00.acc','11.A','11.A_focus','01.A_focus','11.A_logit_focus','11.pred']:
            eq(deep[k],pulse[k])
        assert all(job['status']=='ok' for job in read(inputs/t/'cost.json')['jobs'].values())
    print('registered panels',nreg,'answer-grid cells',variants,'replayed cells',reruns)
    print('verified parent columns',checked,'bootstrap intervals',nb)
    assert variants==8*reruns and nreg==28
    if args.strata:
        with args.strata.open('w',encoding='utf8',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
    location=[row for t in 'QEL'for row in location_scores(inputs/t)]
    for r in location:
        if r['start']==0 and r['estimand']=='directional_reversal':print(r['model'],'directional reversal %.2f pp'%(100*r['mean']))
    if args.location:
        with args.location.open('w',encoding='utf8',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(location[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(location)
    if (HERE/'SHA256SUMS').exists():
        lines=(HERE/'SHA256SUMS').read_text(encoding='utf8').splitlines()
        for line in lines:
            h,p=line.split('  ',1)
            assert sha(HERE/p)==h,p
        print('verified files',len(lines))
if __name__=='__main__':main()
