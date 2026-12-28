"""Aggregate exact matched-location contrasts, controlling for adjacent depth and parity."""
from probe_summary import j,R,sha,P,ci
from board import cij
import pandas as pd,numpy as np,json,sys
def trial(tag):
    name='Single'+tag;v=j(name);env=v['env'];rows=[]
    assert env['archive']==sha(P/'Doc_phase/doc_phase96.zip') and len(v['items'])==96
    full=env['phases']['center'];assert full==[5,11,17,23,29]
    for e in v['items']:
        for mode,arms in e['cost'].items():
            for direction in ('kl','high'):
                r=dict(qid=e['qid'],image=e['src'],mode=mode,metric=direction)
                a={m:np.mean(vals[direction])for m,vals in arms.items()}
                assert abs(a['base']-a['dup'])<2.e-6
                one=lambda k:a[str(k)]-a['base']
                r['L0']=a['base'];r['center']=np.mean([one(i)for i in full])
                for d in (1,2):
                    diffs=[one(i)-.5*(one(i-d)+one(i+d)) for i in full]
                    for k,u in zip(full,diffs):r[f'l{k}_d{d}']=u
                    r[f'd{d}']=np.mean(diffs)
                if '1' in a and '33' in a:
                    fourth=[one(i)-2*(one(i-2)+one(i+2))/3+(one(i-4)+one(i+4))/6 for i in full]
                    for k,u in zip(full,fourth):r[f'l{k}_d4']=u
                    r['d4']=np.mean(fourth)
                r['single_gap']=.5*(one(17)+one(23)-one(19)-one(21))
                r['pair_gap']=a['17_23']-a['19_21']
                r['Ecenter']=a['17_23']-a['base']-one(17)-one(23)
                r['Elocal']=a['19_21']-a['base']-one(19)-one(21)
                for i in [n for n in a if n.isdecimal()]:r['loss_'+i]=one(i)
                rows.append(r)
    frame=pd.DataFrame(rows);frame.to_csv(R/(name+'_metrics.csv'),index=False)
    result=[]
    for (mode,measure),g in frame.groupby(['mode','metric']):
        assert g.qid.is_unique and g.image.is_unique
        d=dict(tag=tag,mode=mode,metric=measure,n=len(g))
        for k in list(frame)[4:]:cij(d,k,ci(g[k].values))
        result.append(d)
        print(tag,mode,measure,'avg,adv1,adv2,paired,17+23 vs 19+21',*[round(d[z],3)for z in ['center','d1','d2','single_gap','pair_gap']])
    (R/(name+'_summary.json')).write_text(json.dumps(dict(raw=sha(R/(name+'.json')),rows=result),indent=1)+'\n')
if __name__=='__main__':
    for t in sys.argv[1:]:trial(t)
    allrows=[]
    for q in sorted(R.glob('Single?_summary.json')):allrows+=json.loads(q.read_bytes())['rows']
    if allrows:pd.DataFrame(allrows).to_csv(R/'single.csv',index=False)