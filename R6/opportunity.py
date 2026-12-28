"""Decision condition under the binary separable *calibration* policy. Measures opportunity costs, not accuracy."""
from score import R,get,canonical_name
import pandas as pd,numpy as np
from value_plan import select
def values(v,b):
    rows={0:0.}
    for score,cost in zip(v,b):
        for k,a in list(rows.items()):rows[k+cost]=max(a+score,rows.get(k+cost,-np.inf))
    return rows
def contrast(v,b,B):
    alt=values(v[:-1],b[:-1]);on=B-b[-1]
    return alt[B]-alt[on],v[-1]+alt[on]-alt[B]
def run():
    records=[];all_rows=[]
    for tag in 'NMBE':
        x=get(canonical_name('Price',tag))['env'];r=x['prior'];a=r['sources']['global'][-1]
        assert a==len(r['price'])-1
        p=r['price'];u=min(p);b=[i//u for i in p];B=r['bill']['global']//u
        cal=x['cal'];plans=[select(r,cal)]+[select(r,cal[:i]+cal[i+1:])for i in range(len(cal))]
        d=plans[0];assert d['sets']==x['policy']['sets']
        for name in ('writer','read','joint'):
            v=d['measures'][name]
            t,gap=contrast(v,b,B)
            assert abs(gap)>1e-10 and (a in d['sets'][name])==(gap>0)
            loo=[contrast(w['measures'][name],b,B)[1]for w in plans[1:]]
            records.append(dict(tag=tag,score=name,shared_owner=a,unit_bytes=u,capacity=B,cost=b[-1],
              value=v[-1],foregone=t,margin=gap,min_margin=min(loo),max_margin=max(loo)))
            for j in range(b[-1],sum(b[:-1])+1):
                t,gap=contrast(v,b,j)
                all_rows.append(dict(tag=tag,score=name,capacity=j,all=sum(b),cost=b[-1],standard=int(j==B),
                         margin=gap,selected=int(gap>0)))
    f=pd.DataFrame(records);f.to_csv(R/'opportunity.csv',index=False)
    pd.DataFrame(all_rows).to_csv(R/'capacity_sensitivity.csv',index=False)
    print(f[['tag','score','capacity','value','foregone','margin','min_margin','max_margin']].round(5).to_string(index=False))
if __name__=='__main__':run()