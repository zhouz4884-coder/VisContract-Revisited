"""Join reconstructed controls with the original per-file evidence by image, question and digest."""
from pathlib import Path
from probe_summary import R,P,ci,sha,j
from mini_summary import grade
import numpy as np,pandas as pd,hashlib,json,sys
def policy():
    x=j('FilesMini');p=j('ProjectG');r=j('ReplayG')
    assert len(x['items'])==len(p['items'])==len(r['items'])==384
    def envcheck(a):return hashlib.sha256((json.dumps(a,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
    assert x['env']['source']==p['env']['source'] and r['env']['source']==envcheck(p['env']) and r['env']['vision_removed']
    assert p['env']['script']==r['env']['script'] and p['env']['prefix']==x['env']['script']
    def equal(a,b):return all(a[u]==b[u]for u in ('text','ids','eos'))
    rows=[];timing=[];controls=[]
    for w,pg,rg in zip(x['items'],p['items'],r['items']):
        assert w['src']==pg['src']==rg['src'] and w['index']==pg['index']==rg['index'] and w['tag']==pg['set']==rg['set']
        assert pg['full_hash']==w['cost']['sqrt']['sha'] and pg['slim']+pg['shared']==w['cost']['sqrt']['bytes']
        assert pg['projection']==32+6*4+262+256*2560*2 and pg['shared_hash']==r['env']['shared']
        if 'kv_error'in pg:controls.append(pg['kv_error'])
        assert len(w['rows'])==len(rg['rows'])
        for z,q in zip(w['rows'],rg['rows']):
            key=z['qid'];assert key==q['qid']
            y=q['trials'][0]['projection']['y']
            rec=dict(task=w['tag'],qid=key,image=w['src'],projection=100*grade(key,y['text']),bf=100*grade(key,z['replay']['text']),
                 same=int(equal(y,z['replay'])),total=pg['projection'],per=pg['slim'],shared=pg['shared'])
            rows.append(rec)
            for h,trial in enumerate(q['trials']):
                if 'factored' in trial:
                    assert equal(trial['factored']['y'],z['output']['sqrt'])
                    for label,v in trial.items():
                        timing.append(dict(task=w['tag'],qid=key,image=w['src'],repeat=h,arm=label,**{k:v[k] for k in ['load_ms','first_ms','total_ms','peak','kv_bytes']}))
    f=pd.DataFrame(rows);t=pd.DataFrame(timing)
    assert len(f)==480 and f.qid.is_unique and len(controls)==6
    assert t.qid.nunique()==48 and t.image.nunique()==36 and t.groupby(['qid','arm']).size().eq(2).all()
    f.to_csv(R/'projected_answers.csv',index=False);t.to_csv(R/'projected_timings.csv',index=False)
    first=f.iloc[0];s=dict(pages=len(x['items']),questions=len(f),same_sequence=int(f.same.sum()),kv_controls=controls,paired=len(t)//4,
        projected=int(first.total),stream=int(first.per),shared=int(first.shared),crossover=int(np.ceil(first.shared/(first.total-first.per))),
        timings={},answers={},inputs={n:sha(R/(n+'.json'))for n in ['ProjectG','ReplayG','FilesMini']})
    for kind,g in t.groupby('arm'):
        s['timings'][kind]={k:float(g[k].median())for k in ['load_ms','first_ms','total_ms','peak','kv_bytes']}
    for kind,g in f.groupby('task'):
        s['answers'][kind]=dict(projected=float(g.projection.mean()),replay=float(g.bf.mean()),same=int(g.same.sum()),n=len(g))
    diff=t.groupby(['image','arm']).first_ms.mean().unstack()
    s['first_ms_mean_gap']=ci((diff.projection-diff.factored).to_numpy())
    print({k:v for k,v in s.items() if k!='inputs'})
    (R/'project_summary.json').write_text(json.dumps(s,indent=1)+'\n')
def low():
    v=j('LowG');p=j('FilesMini')
    assert v['env']['source']==p['env']['source'] and len(v['items'])==384
    rows=[];methods=[k for k in v['env']['settings'] if k!='duplicate']
    for a,b in zip(v['items'],p['items']):
        assert a['set']==b['tag'] and a['index']==b['index'] and a['src']==b['src'] and len(a['rows'])==len(b['rows'])
        for z,y in zip(a['rows'],b['rows']):
            assert z['qid']==y['qid'] and z['output']['sqrt']['ids']==z['output']['duplicate']['ids']
            u=dict(task=a['set'],qid=z['qid'],image=a['src'])
            for k in methods:
                rec=z['output'][k];u[k]=100*grade(u['qid'],rec['text']);u['trunc_'+k]=int(not rec['eos'])
                if k=='bf' or k in y['output']:
                    orig=y['replay'] if k=='bf' else y['output'][k]
                    u['same_'+k]=int(orig['ids']==rec['ids'] and orig['eos']==rec['eos'])
            rows.append(u)
    f=pd.DataFrame(rows);assert f.qid.is_unique and len(f)==480
    f.to_csv(R/'low_scores.csv',index=False);out=[]
    comps=[('sqrt','linear'),('sqrt','calibrated'),('sqrt','global5'),('sqrt','flat'),('sqrt_uniform','linear_uniform'),
        ('sqrt_ring','linear_ring'),('sqrt','sqrt_ring'),('sqrt','sqrt_uniform'),('sqrt_ring','global5_ring'),('linear','flat')]
    for k,g in f.groupby('task'):
        z=dict(task=k,images=g.image.nunique(),questions=len(g))
        for p0 in g.columns[3:]:z[p0]=float(g[p0].mean())
        for i,j0 in comps:
            d=(g[i]-g[j0]).groupby(g.image).mean().values;key=i+'-'+j0
            z[key],z[key+'_lo'],z[key+'_hi']=ci(d)
        print(k,*(round(z[y],2)for y in methods));out.append(z)
    pd.DataFrame(out).to_csv(R/'low.csv',index=False)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='ReplayG':policy()
        if name=='LowG':low()