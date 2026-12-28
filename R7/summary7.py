"""All labels and references remain on the workstation. Units are independent parent images."""
from pathlib import Path
import sys,hashlib,json,math,numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P/'results';R.mkdir(exist_ok=True)
old=P.parent/'R6'
sys.path[:0]=[str(old/'Doc_test'),str(old/'Chart_test'),str(old)]
from score import grade,tab,digest
def read(name):
    x=json.loads((R/(name+'.json')).read_bytes())
    assert len(x['items'])==len(x['attestation']['items'])
    return x
def put(name,x):
    (R/(name+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.item())+'\n',encoding='utf8')
def prepare(name):
    z=read(name);h=z['env'];tag=h['key'];v=h['prior']
    assert h['engine']==digest(old/'engine4.py') and v==json.loads((old/'predictions.json').read_bytes())['methods'][tag]
    pr=json.loads((old/'results'/('Price'+('Fix'if tag=='B'else '')+tag+'.json')).read_bytes())
    assert h.get('origin')==pr['attestation']['env']or h.get('design',{}).get('calibration')==pr['attestation']['env']
    d=pr['env'];assert d['prior']==v
    return z,d
def gradepanel(z):
    h=z['env'];tag=h['key'];v=h['prior']
    panel=[];assert len(z['items'])==192
    ids={t:json.loads((old/(t.title()+'_test')/(t+'_test96.json')).read_bytes())for t in ['doc','chart']}
    from zipfile import ZipFile
    pixels={}
    for t in ids:
        with ZipFile(old/(t.title()+'_test')/(t+'_test96.zip'))as archive:pixels[t]=json.loads(archive.read('index.json'))
    for j,r in enumerate(z['items']):
        t=r['task'];key=r['qid'];ix=r['index'];a=r['inputs'];ref=ids[t][ix];y=r['answers']
        assert ix==j%96 and t==('doc' if j<96 else 'chart')and ref['qs'][0]['id']==key and pixels[t][ref['index']]['sha']==r['src']
        assert a['m']==(a['n']+15)//16 and a['length']+24<v['window']and a['length']-a['end']<65 and a['shared_controls']==2*v['shared']
        row=dict(tag=tag,task=t,index=ix,image=r['src'],qid=key,N=a['n'],m=a['m'],suffix=a['length']-a['end'])
        for k,b in y.items():
            row[k]=grade(key,b['text']);row['cut_'+k]=int(not b['eos'])
        if r['native']:row['native']=int(r['native']==y['full'])
        panel.append(row)
    f=pd.DataFrame(panel)
    assert f.image.is_unique and f.qid.is_unique and f.native.count()==16
    return f
def roll(name,f,arms,pairs):
    f.to_csv(R/(name+'_scores.csv'),index=False);recs=[]
    for task,g in f.groupby('task'):
        s=dict(tag=g.tag.iloc[0],task=task,n=len(g),checked=int(g.native.count()),match=int(g.native.sum()))
        for k in arms:s[k]=float(g[k].mean());s['cut_'+k]=int(g['cut_'+k].sum())
        for a,b,n in pairs:
            gap=g[a]-g[b];tab(s,a+'-'+b,gap.values,n)
            s[a+'-'+b+'_wins']=int((gap>0).sum());s[a+'-'+b+'_losses']=int((gap<0).sum())
        recs.append(s)
    put(name+'_summary',dict(sha=digest(R/(name+'.json')),rows=recs))
    return recs
def access(name):
    z,env=prepare(name);h=z['env'];d=h['design'];v=h['prior']
    assert h['script']==digest(P/'reader.py') and h['protocol']==digest(P/'读者验证.md')
    c=d['consumers'];assert c==[i for i,a in enumerate(v['owner'])if a==d['owner']]
    assert d['selected']==max(c[1:],key=lambda j:sum(u['read'][j]for u in env['cal']))
    assert d['prev']==v['sources']['global'][-2]and v['price'][d['prev']]==v['price'][d['owner']]
    for label,who in [('prev',d['prev']),('writer',c[0]),('peak',d['selected']),('end',c[-1])]:
        assert set(d['actions'][label])==set(c+[d['prev']])-{who}
    assert all(r['duplicate']and r['answers']['duplicate']==r['answers']['peak']for r in z['items'])
    f=gradepanel(z);f['native_top']=[r['top_same']for r in z['items']]
    pairs=[('peak','writer',8),('peak','end',8),('peak','prev',4),('shared','peak',4),('shared','without_peak',4),('shared','thin',4),('peak','thin',4)]
    data=roll(name,f,d['actions'],pairs)
    for r in data:print(name,r['task'],*(round(r[k],2)for k in ('full','thin','prev','writer','peak','end','shared','without_peak','peak-writer_family_lo','peak-end_family_lo')))
def pool(base,dest):
    data=[row for p in sorted(R.glob(base+'?_summary.json'))for row in json.loads(p.read_bytes())['rows']]
    if data:pd.DataFrame(data).to_csv(R/(dest+'.csv'),index=False)
if __name__=='__main__':
    for nm in sys.argv[1:]:access(nm)
    pool('Access','access')