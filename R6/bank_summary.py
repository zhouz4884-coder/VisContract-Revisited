"""Checks physical per-source BF16 file reads against intervention controls."""
from pathlib import Path
import sys,math,json,pandas as pd,numpy as np,hashlib
from score import R,P,get,put,tab,digest,grade
def report(k):
    write=get('Store'+k);read=get('Replay'+k)
    env=write['env'];r=env['prior']
    assert env['script']==read['env']['script'] and read['env']['vision_removed']
    assert write['attestation']['env']==read['env']['origin']
    assert len(write['items'])==len(read['items'])==192
    data=[];checks=[]
    for a,b in zip(write['items'],read['items']):
        f=a['file'];q=a['qid'];dense=f['cut']*sum(r['price']);N=f['N']
        assert f['dense']==dense
        assert f['sha']==b['sha'] and q==b['qid'] and f['bytes']==b['bytes']
        assert f['vision']==r['bill']['global']*N
        assert f['header']==4*(8+r['n']+3*len(r['price']))
        assert f['common']==sum(r['price'])*(f['cut']-N)
        assert f['bytes']==f['header']+f['common']+f['vision']
        assert a['dup']and a['answers']['globalOnly']==a['answers']['repeat']
        rec=dict(tag=k,task=a['set'],qid=q,image=a['src'],N=N,dense=dense,file=b['bytes'],common=f['common'],visual=f['vision'],header=f['header'],
                 agreement=int(a['answers']['globalOnly']==b['answer']))
        for lab,out in {**a['answers'],'archive':b['answer']}.items():
            rec[lab]=grade(q,out['text']);rec['trunc_'+lab]=int(not out['eos'])
        if 'native' in f:
            rec['native_match']=int(f['native']==a['answers']['full']);rec['kv_shift']=f['kv_drift']
        data.append(rec)
    df=pd.DataFrame(data)
    assert df.qid.is_unique and df.image.is_unique
    df.to_csv(R/('Store'+k+'_scores.csv'),index=False)
    arms=['full','globalOnly','thin','uncorrected','local','joint','mass','blind','archive']
    out=[]
    for task,f in df.groupby('task'):
        d=dict(tag=k,task=task,n=len(f),dense=int(f.dense.sum()),files=int(f.file.sum()),
              pct=100*f.file.sum()/f.dense.sum(),image_pct=100*r['bill']['global']/sum(r['price']),
              agreement=int(f.agreement.sum()),native_match=int(f.native_match.sum()),checked=int(f.native_match.count()),shift=float(f.kv_shift.max()))
        for lab in arms:d[lab]=float(f[lab].mean())
        for key in arms:
            if key!='globalOnly':tab(d,'globalOnly-'+key,(f.globalOnly-f[key]).values,12)
        print(k,task,round(d['pct'],2),*[round(d[u],2)for u in arms],d['agreement'],d['native_match'],d['checked'],d['shift'])
        out.append(d)
    put('Bank'+k+'_summary',dict(input_hash=[digest(R/(u+k+'.json'))for u in ['Store','Replay']],rows=out))
def pool():
    items=[rec for p in sorted(R.glob('Bank?_summary.json'))for rec in json.loads(p.read_bytes())['rows']]
    if items:pd.DataFrame(items).to_csv(R/'archive.csv',index=False)
if __name__=='__main__':
    for tag in sys.argv[1:]:report(tag)
    pool()