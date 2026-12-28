"""Read-only paired on per-image internal losses. Reports all predeclared alternatives."""
from pathlib import Path
import json,numpy as np,hashlib,sys,csv
from collections import defaultdict
P=Path(__file__).resolve().parent
R=P/'results';R.mkdir(exist_ok=True)
def j(n):return json.loads((R/(n+'.json')).read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def ci(vals,seed=20261228):
    x=np.array(vals,dtype=np.float64);assert x.ndim==1 and len(x)>0 and np.isfinite(x).all()
    draws=np.random.default_rng(seed).integers(len(x),size=(10000,len(x)))
    return [round(x.mean().item(),7),*[round(float(v),7) for v in np.quantile(x[draws].mean(1),(.025,.975))]]
def summarize(n):
    import choose
    cal=j('Cal'+n);v=j('Val'+n);setting=v['env']['rules'];terms=setting['pairs']
    assert choose.choose(cal['items'])['pairs']==terms
    a={r['image'] for r in cal['items']}
    assert len(a)==len(cal['items'])==12
    R0=[r['image'] for r in v['items']]
    assert len(R0)==len(set(R0))==51 and not a.intersection(R0)
    rep=dict(name=n,model=v['env']['name'],sources=[sha(R/(f+'.json')) for f in ('Cal'+n,'Val'+n)],calibration=setting,sets={})
    for tag in ('doc','text','pool'):
        vv=[r for r in v['items'] if tag=='pool' or r['set']==tag]
        m=len(vv)
        vals=defaultdict(lambda:defaultdict(list))
        for r in vv:
            assert r['duplicate']
            for e in r['checks']:
                for label in e['tags']:
                    w=vals[label]
                    w['matched'].append(np.mean(e['matched']))
                    for mode in ('hi','lo'):
                        v2=e[mode]
                        for k,h in v2.items():
                            w[mode+'_'+k].append(np.mean(h))
                            w[mode+'First_'+k].append(h[0])
                        assert abs(w[mode+'_F'][-1]+w[mode+'_C'][-1]-w[mode+'_E'][-1])<.00015
                        assert abs(w[mode+'_pure'][-1]+w[mode+'_direction'][-1]-w[mode+'_F'][-1])<.002
        group=dict(n=m,first_native_same=sum(z['ctl']['native_replay_same'] for z in vv),
          teacher_stable=sum(z['teacher_match'] for z in vv),native_kl=ci([z['ctl']['kl_native'] for z in vv]),targets={})
        for k,vm in vals.items():
            s=dict(pair=terms[k])
            for name,x in vm.items():
                s[name]=ci(x)
                if name in ('hi_E','lo_E','matched'):
                    s['proposed_minus_'+name]=ci(np.subtract(vals['proposed'][name],x));s[name+'_wins']=int(sum(np.array(x)>0))
            group['targets'][k]=s
        rep['sets'][tag]=group
        print(n,tag,group['first_native_same'],group['teacher_stable'],[(k,u['pair'],round(u['hi_E'][0],3),round(u['lo_E'][0],3),round(u['matched'][0],3))for k,u in group['targets'].items() if k in ('proposed','tail','positive','reverse')])
    (R/f'Probe{n}.json').write_text(json.dumps(rep,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
    return rep
if __name__=='__main__':
    for tag in sys.argv[1:]:summarize(tag)
