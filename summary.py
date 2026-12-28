"""Assemble task-matched page paired estimates. Different trials are never counted as extra questions."""
from pathlib import Path
import hashlib,json,sys
import pandas as pd
import numpy as np
P=Path(__file__).parent/'结果'
def d(k):return json.loads((P/(k+'.json')).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summarize(names):
    f=pd.concat([pd.read_csv(P/(name+'.csv'),dtype={'sample':str,'page':str,'policy':str}) for name in names],ignore_index=True)
    assert not f.duplicated(['sample','policy']).any()
    return f
def run(block,groups,pairs):
    print(block)
    f=pd.concat([summarize(a) for a in groups],ignore_index=True)
    f['logical']=f.reads/(f.N*(36 if block.startswith('q3') else 28))
    assert not f.duplicated(['sample','policy']).any()
    z=f.pivot(index=['page','sample'],columns='policy',values='score')
    assert z.notna().all().all()
    p=z.groupby(level=0).mean()
    assert max(p.shape)>1
    boot=np.random.default_rng(20261227).integers(len(p),size=(10000,len(p)))
    def ci(y):
        return [round(float(x)*100,4) for x in [np.mean(y),*np.quantile(y[boot].mean(1),(.025,.975))]]
    out=dict(inputs={n:sha(P/(n+'.csv')) for g in groups for n in g},n=len(z),pages=len(p),quality={},comparisons={},files={})
    for policy,u in f.groupby('policy'):
        out['quality'][policy]=dict(mean=round(100*p[policy].mean(),4),exact=None if u.exact.isnull().all() else int(u.exact.sum()),logical_frac=round(u.logical.mean(),6),truncated=int((~u.eos).sum()))
    cost={}
    for group in groups:
        for name in group:
            for item in d(name)['files']:
                for key,rec in item.get('cost',{}).items():
                    cost.setdefault(key,[]).append((rec['bytes'],(rec['N']+rec['S'])*28*2048))
    for k,y in cost.items():
        yy=np.array(y);r=100*yy[:,0]/yy[:,1]
        out['files'][k]=dict(weighted_pct=round(100*yy[:,0].sum()/yy[:,1].sum(),5),median_pct=float(np.median(r)),max_pct=float(np.max(r)),mean_bytes=float(np.mean(yy[:,0])))
    for a,b in pairs:
        if a not in z or b not in z:continue
        gap=z[a]-z[b]
        out['comparisons'][a+' vs '+b]=dict(delta=ci((p[a]-p[b]).values),question_up=int((gap>1e-9).sum()),question_down=int((gap< -1e-9).sum()),page_up=int((p[a]>p[b]).sum()),page_down=int((p[a]<p[b]).sum()))
    print('pages',len(p),'primary',list(out['comparisons'].items())[:1])
    (P/(block+'_paired.json')).write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    z.to_csv(P/(block+'_scores.csv'))
    return out
pairs=[('m1-route','m1-fixed'),('m1-route','m1-all'),('m1-route','m0-all'),('m1-route','m0-route'),('m1-route','short-route'),('m1-route','long-route'),
 ('m1-route','bf16'),('twelve-route','twelve-all'),('twelve-route','twelve-fixed'),('twelve-all','flat-no_bias'),('twelve-all','twelve-no_bias'),('twelve-all','bf16'),('twelve-all','m1-route'),('twelve-all','m0-all'),('twelve-all','full-all'),('twelve-all','one-all'),('short-route','m1-fixed'),('long-route','m1-fixed'),('long-route','m0-all'),('long-route','short-route'),('long-route','bf16'),('long-route','m1-all')]
if __name__=='__main__':
    run('doc',[['AM1','AM2'],['LP1','LP2'],['Dref1','Dref2']],pairs)
    run('text',[['AM3'],['LP3'],['TRef']],pairs)
    if (P/'HoldB.csv').exists():run('confirmation',[['HoldA','HoldB'],['ConfirmBF']],pairs)
    for k in ('q3doc','q3text'):
        name='Q3D' if k=='q3doc' else 'Q3T'
        name=name+"A"
        if (P/(name+'.csv')).exists():run(k,[[name]],[('m1','fixed'),('m1','thin'),('m1','full'),('m1','short'),('m1','long'),('m1','early'),('11','00'),('full','00')])

    wp=[('every','front'),('every','middle'),('middle','front'),('every','open'),('every','front8'),('step8','front8'),('step8','open'),('front8','front')]
    run('window_doc',[['W1','W2']],wp)
    run('window_text',[['W3']],wp)
    if (P/'P32.csv').exists() and (P/'P27r.csv').exists():
        run('relocation',[['P32','P27r']],[('spaced-route','immediate-route'),('spaced-route','middle-route'),('middle-route','immediate-route')])

    if (P/'Base32.csv').exists() and (P/'Base27.csv').exists():
        run('extra_pair',[['P32','P27r'],['Base32','Base27']],[('spaced-route','twelve-all'),('spaced-route','full-all'),('spaced-route','flat-no_bias'),('spaced-route','twelve-route'),('middle-route','twelve-all')])
