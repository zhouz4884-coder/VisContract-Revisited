"""Local-only paired scoring by independent source image. No labels leave the workstation."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys,hashlib,math
from functools import lru_cache
from prior import digest,plan
P=Path(__file__).resolve().parent;R=P/'results';R.mkdir(exist_ok=True)
sys.path[:0]=[str(P/'Doc_test'),str(P/'Chart_test')]
import score_r6doc as doc,score_r6chart as chart
LOCK=json.loads((P/'predictions.json').read_bytes())
def get(name):return json.loads((R/(name+'.json')).read_bytes())
def canonical_name(stage,tag,tail=''):
    return stage+('Fix' if tag=='B' and (R/(stage+'FixB'+tail+'.json')).exists()else '')+tag+tail
def put(name,data):(R/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=1,default=lambda v:v.item(),allow_nan=False)+'\n',encoding='utf-8')
@lru_cache(None)
def draws(n):return np.random.default_rng(6122811).integers(n,size=(50000,n))
def bounds(x,num=1):
    a=np.asarray(x,dtype=float);assert len(a)>0 and a.ndim==1 and np.isfinite(a).all()
    u=a[draws(len(a))].mean(1)
    low,up,j,k=np.quantile(u,[.025,.975,.025/num,1-.025/num])
    return list(map(float,[a.mean(),low,up,j,k]))
def tab(row,name,x,num=1):
    for key,value in zip(('','_lo','_hi','_family_lo','_family_hi'),bounds(x,num)):row[name+key]=value
def grade(qid,s):
    return 100*float(doc.score_id(qid,s) if qid.startswith('r6doc:') else chart.score_id(qid,s))
def metric(raw):
    return {k:float(np.mean(v))for k,v in raw.items()}
def local(d,ix):
    h=lambda u:d['r'+str(u)]
    b=lambda i:h(i)-.5*(h(i-2)+h(i+2))
    return dict(d=h(ix),n1=h(ix)-.5*(h(ix-1)+h(ix+1)),b=b(ix),t=b(ix)-.5*(b(ix-1)+b(ix+1)))
def region(d,r,what):
    band=r[what]
    if not band:return {}
    items=[local(d,t) for t in band]
    answer={k:float(np.mean([i[k]for i in items]))for k in items[0]}
    if len(band)>1:
        for k in ('b','t'):answer[k+'_minloo']=float(min(np.mean([v[k]for a,v in enumerate(items)if a!=i])for i in range(len(band))))
    return answer
def build(name):
    v=get(name);env=v['env'];tag=env['key'];r=env['prior']
    assert r==LOCK['methods'][tag] and env['predictions']==digest(P/'predictions.json')
    assert env['inputs']==LOCK['input']
    for f,h in env['inputs'].items():
        assert digest(P/('Chart_test'if f.startswith('chart')else 'Doc_test')/f)==h
    ids={k:json.loads((P/s).read_bytes())for k,s in [('doc','Doc_test/doc_test96.json'),('chart','Chart_test/chart_test96.json')]}
    groups=r['groups'];seen=set();rows=[];refs=[];all_layers=[]
    for e in v['items']:
        task=e['set'];ix=e['index'];key=e['qid'];source=e['src']
        meta=ids[task][ix];assert meta['qs'][0]['id']==key and key not in seen;seen.add(key)
        if 'sha' in meta:assert meta['sha']==source
        c=e['control'];x=e['input'];assert c['duplicate']and x['m']==math.ceil(x['n']/16)
        assert not r['window'] or x['length']+24<r['window']
        assert x['shared_controls']==2*r['shared']
        y=e['answers'];d=metric(e['loss']);assert abs(d['full'])<2.e-5
        g={k:grade(key,z['text'])for k,z in y.items()}
        for k,b in env['aliases'].items():assert y[k]==y[b]
        row=dict(tag=tag,task=task,index=ix,image=source,qid=key,N=x['n'],m=x['m'],length=x['length'],native_first=int(c['top_same']),
            native_kl=c['kl_to_native'],teacher_hit=int(c['teacher_stable']),rep=int(c['repeat']),**g)
        row['trunc']=int(not y['full']['eos'])
        if c['native'] is not None:
            row['native_score']=grade(key,c['native']['text'])
            row['native_ids']=int(c['native']['ids']==y['full']['ids'] and c['native']['eos']==y['full']['eos'])
        for k in y:
            row['d_'+k]=d[k];row['exact_'+k]=int(y[k]['ids']==y['full']['ids'])
        for k in ['drop','keep']:
            z=1 if k=='keep'else -1
            for alt,p,q in [('near','left','right'),('two','pre2','post2'),('vs_last','last','last')]:
                a,b,e0=k+'_center',k+'_'+p,k+'_'+q
                row[k+'_'+alt]=z*(g[a]-.5*(g[b]+g[e0]))
                row['kl_'+k+'_'+alt]=-z*(d[a]-.5*(d[b]+d[e0]))
            v0=('sourceDrop_' if k=='drop' else 'sourceKeep_')
            a,b=v0+'global',v0+'equal_cost'
            row[k+'_source']=z*(g[a]-g[b]);row['kl_'+k+'_source']=-z*(d[a]-d[b])
        if r['shared']:
            for s,z in [('tail',-1),('alone',1)]:
                row[s+'_source']=z*(g[s+'_sharedG']-g[s+'_sharedL'])
                row['kl_'+s+'_source']=-z*(d[s+'_sharedG']-d[s+'_sharedL'])
        for what in ('private','reuse','middle'):
            for k,w in region(d,r,what).items():row[what+'_'+k]=w
        for alt,act in [('primary',e['loss']),*list(e.get('extra',{}).items())]:
            t=metric(act)
            for idx in range(r['n']):
                layer=dict(tag=tag,image=source,qid=key,task=task,variant=alt,layer=idx,owner=r['owner'][idx],
                    layout='ordinary' if tag=='H'else 'global' if idx in r['full'] else 'local',
                    risk=t['r'+str(idx)],first=act['r'+str(idx)][0],source_risk=t['s'+str(r['owner'][idx])])
                if idx in r['groups']['center']:layer.update(local(t,idx))
                all_layers.append(layer)
            if 'extra' in e:
                rv=region(t,r,'private')
                refs.append(dict(tag=tag,image=source,qid=key,variant=alt,**rv))
        rows.append(row)
    f=pd.DataFrame(rows);layers=pd.DataFrame(all_layers)
    assert len(f)==192 and f.image.is_unique and f.qid.is_unique
    assert f.groupby('task').size().to_dict()=={'chart':96,'doc':96}
    f.to_csv(R/(name+'_scores.csv'),index=False);layers.to_csv(R/(name+'_layers.csv'),index=False)
    summary=[];checks=[];perlayer=[]
    for task,h in f.groupby('task'):
        stats=dict(tag=tag,task=task,n=len(h),images=h.image.nunique(),native_first=int(h.native_first.sum()),native_ids=int(h.native_ids.sum()),native_n=int(h.native_ids.count()),
             teacher=int(h.teacher_hit.sum()),repeat=int(h.rep.sum()),trunc=int(h.trunc.sum()),min_img=int(h.N.min()),max_img=int(h.N.max()),max_length=int(h.length.max()),
             native_kl=float(h.native_kl.mean()),native_kl_max=float(h.native_kl.max()))
        for k in y:
            stats[k]=float(h[k].mean());stats['d_'+k]=float(h['d_'+k].mean())
        for k in h:
            if k.startswith(('private_','reuse_','middle_'))or any(k.startswith(p) for p in ('drop_','keep_','kl_','tail_source','alone_source'))and k not in y:
                if k in ['private_b','private_t','reuse_b','reuse_t']:m=6
                elif k.endswith('_source'):m=24
                else:m=12
                tab(stats,k,h[k],m)
        # Jackknife over center location on per-location means; never treat layers as independent images.
        cols=layers[(layers.variant=='primary')&(layers.task==task)]
        for index,parts in cols.groupby('layer'):
            rl={k:parts.iloc[0][k]for k in ['tag','task','layer','owner','layout']}
            for measure in ('risk','source_risk','first','n1','b','t'):
                if parts[measure].notna().all():tab(rl,measure,parts[measure])
            perlayer.append(rl)
        for area in ('private','reuse'):
            ids=r[area]
            if len(ids)>1:
                for measure in ('b','t'):
                    loc=cols[cols.layer.isin(ids)].groupby('layer')[measure].mean()
                    stats[area+'_loo_'+measure]=float(min((loc.sum()-v)/(len(loc)-1) for v in loc))
        summary.append(stats)
        print(name,task,{k:round(stats[k],4)for k in ['full','thin','drop_near','keep_near','private_b','private_t','keep_source']},'native',stats['native_first'],stats['native_ids'],stats['native_n'])
    if refs:
        for key,b in pd.DataFrame(refs).groupby('variant'):
            s=dict(tag=tag,variant=key,n=len(b));tab(s,'b',b.b,6);tab(s,'t',b.t,6);checks.append(s)
    put(name+'_summary',dict(input_sha=digest(R/(name+'.json')),summary=summary,tests=checks,layers=perlayer))
def pool():
    files=[R/(canonical_name('Main',t,'_summary')+'.json')for t in 'GHKANMBE' if (R/(canonical_name('Main',t,'_summary')+'.json')).exists()]
    for field,key in [('summary','panel'),('layers','layers'),('tests','robust')]:
        rows=[row for q in files for row in json.loads(q.read_bytes())[field]]
        if rows:pd.DataFrame(rows).to_csv(R/(key+'.csv'),index=False)
if __name__=='__main__':
    for tag in sys.argv[1:]:build(tag)
    pool()