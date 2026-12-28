"""Compare old independent reader and user-visible same-file alternatives, matching every SHA and prompt."""
import numpy as np,pandas as pd,json,sys
from probe_summary import R,j,ci,sha
from outcomes import answer
from board import cij
def score(name):
    tag=name[-1];v=j(name);same=j('Files'+tag);arm=v['env']['arm'];assert v['env']['source']==same['env']['source']
    assert len(v['items'])==len(same['items'])==168
    def pair(y):return y['ids'],y['text'],y['eos']
    rows=[]
    for e,orig in zip(v['items'],same['items']):
        assert e['src']==orig['src'] and e['set']==orig['tag'] and e['N']==orig['N'] and e['index']==orig['index']
        cost=orig['cost'][arm];assert e['bytes']==cost['bytes'] and e['file']==cost['sha']
        assert len(e['rows'])==len(orig['rows'])==2
        for r,o in zip(e['rows'],orig['rows']):
            key=r['qid'];assert key==o['qid']
            raw=o['output'][arm];result=r['out']
            if 'plain' in result:assert pair(result['plain'])==pair(raw)
            row=dict(qid=key,image=e['src'],task=e['set'],bytes=cost['bytes'],control=int('plain' in result))
            for k,y in {'plain':raw,'native':o['native'],'replay':o['replay'],'naive':result['naive'],'count':result['count']}.items():
                row[k]=100*answer(key,y['text'])[0]
                row['trunc_'+k]=int(not y.get('eos',y.get('end',True)))
            row['same_naive']=int(pair(result['naive'])==pair(result['count']))
            row['same_raw']=int(pair(raw)==pair(result['count']))
            rows.append(row)
    f=pd.DataFrame(rows);f.to_csv(R/(name+'_scores.csv'),index=False)
    assert f.qid.is_unique and f.image.nunique()==168 and f.control.sum()==8
    table=[]
    for k,g in f.groupby('task'):
        d=dict(tag=tag,task=k,n=len(g),images=g.image.nunique(),arm=arm)
        for z in ['native','replay','plain','count','naive','same_raw','same_naive']:
            d[z]=round(float(g[z].mean()),5)
        for a,b in [('count','plain'),('naive','plain'),('count','naive'),('count','replay')]:
            u=g[a]-g[b]
            cij(d,a+'-'+b,ci(u.groupby(g.image).mean().values))
            d[a+'-'+b+'_up']=int((u>1e-8).sum())
            d[a+'-'+b+'_down']=int((u< -1e-8).sum())
        table.append(d)
        print(name,k,arm,*(d[z]for z in ['replay','plain','naive','count','count-plain_low','count-plain_high','count-naive_low','count-naive_high']))
    (R/(name+'_summary.json')).write_text(json.dumps(dict(raw=sha(R/(name+'.json')),rows=table),indent=1)+'\n')
if __name__=='__main__':
    for v in sys.argv[1:]:score(v)
    s=[]
    for f in sorted(R.glob('Count?_summary.json')):s+=json.loads(f.read_bytes())['rows']
    if s:pd.DataFrame(s).to_csv(R/'count.csv',index=False)