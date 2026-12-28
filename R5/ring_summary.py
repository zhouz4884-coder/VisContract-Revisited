"""Separate post-hoc matched 384-image analyses from the final additional 96-parent experiment."""
import sys,hashlib,json
import numpy as np,pandas as pd
from probe_summary import j,ci,R,P,sha
from mini_summary import grade
from board import cij
def summary(f,name,comp,arms,primary=0):
    assert f.qid.is_unique
    f.to_csv(R/(name+'_scores.csv'),index=False)
    stats=[]
    for task,h in f.groupby('task'):
        assert h.groupby('image').size().nunique()==1
        n=h.image.nunique()
        d=dict(task=task,n=n,questions=len(h))
        for key in arms:
            d[key]=float(h[key].mean())
        rng=np.random.default_rng(6122803)
        samples=rng.integers(n,size=(50000,n))
        for i,(a,b) in enumerate(comp):
            z=h[a]-h[b];key=a+'-'+b
            u=z.groupby(h.image).mean().values
            cij(d,key,ci(u));d[key+'_up']=int((z>1.e-8).sum());d[key+'_down']=int((z< -1.e-8).sum())
            alpha=.025/(primary if i<primary else (len(comp)*f.task.nunique()))
            d[key+'_simlo'],d[key+'_simhi']=np.quantile(u[samples].mean(1),[alpha,1-alpha])
        stats.append(d)
        print(name,task,{k:round(d[k],2) for k in arms})
        if primary:
            for a,b in comp[:primary]:print(a,b,*[round(d[a+'-'+b+s],2)for s in ('','_low','_high','_simlo','_simhi')])
    pd.DataFrame(stats).to_csv(R/(name+'.csv'),index=False)
def low():
    f=pd.read_csv(R/'low_scores.csv',dtype={'qid':str})
    arms=['bf','all','flat','flat_uniform','flat_ring','global5','global5_uniform','global5_ring','calibrated','sqrt','linear','sqrt_ring','linear_ring']
    comp=[('global5_ring',k)for k in arms if k!='global5_ring']
    summary(f,'low_exploration',comp,arms)
def confirm():
    sys.path.insert(0,str(P/'Doc_ring'));import score_ring as doc
    v=j('ConfirmG');meta=v['env'];ref=j('FilesMini')
    assert meta['source']==ref['env']['source']
    assert meta['inputs']==sha(P/'Doc_ring/doc_ring96.zip')and meta['questions']==sha(P/'Doc_ring/doc_ring96.json')
    ids=json.loads((P/'Doc_ring/doc_ring96.json').read_bytes())
    old={u['src'] for u in ref['items']}|{u['src']for u in j('PhaseG')['items']}|set(ref['writer']['layout']['calibration'])
    used=[];arms=[k for k in meta['settings']if k!='duplicate']
    assert all(n<=meta['cost']['global5_ring']for k,n in meta['cost'].items()if k not in ('all','bf'))
    assert len(v['items'])==96
    for i,x in enumerate(v['items']):
        assert x['src']==ids[i]['sha'] and x['src']not in old and len(x['rows'])==1
        z=x['rows'][0];key=z['qid'];assert key==ids[i]['qs'][0]['id']
        y=z['output'];assert y['duplicate']['ids']==y['sqrt']['ids']
        r=dict(task='doc',image=x['src'],qid=key)
        for k in arms:r[k]=100*doc.score_id(key,y[k]['text']);r['trunc_'+k]=int(not y[k]['eos'])
        used.append(r)
    f=pd.DataFrame(used);assert f.image.is_unique
    first=['global5','global5_uniform','calibrated_ring','sqrt_ring']
    comp=[('global5_ring',k)for k in first+[k for k in arms if k not in first+['global5_ring']]]
    summary(f,'confirmation',comp,arms,4)
def physical():
    w=j('WRing');r=j('RRing');base=j('FilesMini');low=j('LowG')
    assert w['env']['script']==r['env']['script']==sha(P/'ring_archive.py')
    assert r['env']['origin']==hashlib.sha256((json.dumps(w['env'],ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
    assert w['env']['phases']==[5,11,17,23,29] and w['env']['visual_removed']and r['env']['visual_removed']
    assert len(w['items'])==len(r['items'])==len(base['items'])==len(low['items'])==384
    used=[]
    for x,y,b,q in zip(w['items'],r['items'],base['items'],low['items']):
        assert x['src']==y['src']==q['src']==b['src']and x['file']==y['file'] and x['coverage']==[48,208]
        assert x['file']['bytes']==b['cost']['global5']['bytes']==1944252 and x['file']['counts']==b['cost']['global5']['counts']
        assert len(y['rows'])==len(q['rows'])==len(b['rows'])
        for t,u,h in zip(y['rows'],q['rows'],b['rows']):
            key=t['qid'];assert key==u['qid']==h['qid']
            rec=dict(task=x['set'],qid=key,image=x['src'],bytes=x['file']['bytes'],ring=100*grade(key,t['y']['text']),
                     match=int(t['y']['ids']==u['output']['global5_ring']['ids']),trunc=int(not t['y']['eos']))
            for lab,z in {**h['output'],'bf':h['replay']}.items():rec[lab]=100*grade(key,z['text'])
            used.append(rec)
    f=pd.DataFrame(used);assert len(f)==480
    labels=['bf','all','global5','last','flat','calibrated','sqrt']
    summary(f,'ring_file',[('ring',k)for k in labels],labels+['ring','match'])
if __name__=='__main__':
    for param in sys.argv[1:]:
        if param=='ConfirmG':confirm()
        elif param=='RRing':physical()
        elif param=='LowG':low()