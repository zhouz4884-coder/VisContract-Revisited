"""Held-out fixed-cost priorities. No search over model outputs."""
from pathlib import Path
import json,numpy as np
import tight_plan as tp
from prior import digest
def choices(rule,measures,N,m):
    price=rule['price'];width=np.array(price)//min(price)
    g=rule['sources']['global'];mask=np.isin(np.arange(len(width)),g)
    assert g[-1]==len(width)-1 and (width[mask]==width[g[-1]]).all()
    count=np.bincount(rule['owner'],minlength=len(width));assert count[g[-1]]>1 and (count[g[:-1]]==1).all()
    step=(N-m)//2;B=int(sum(width)*m+step*sum(width[mask]))
    alt=count.copy();alt[g[-1]],alt[g[-2]]=int(count[g[-2]]),int(count[g[-1]])
    coeff=dict(equal=mask*width,reader=count*mask*width,linear=count**2*mask*width,previous=alt*mask*width,
               ungated=count*width,uniform=width,joint=measures['joint'],sumread=measures['read'])
    rows={key:tp.solve(v,width,m,N,B)for key,v in coeff.items()}
    assert np.array_equal(rows['equal'],m+mask*step)
    assert np.array_equal(rows['reader'],tp.schedule(rule,measures,N,m)[0]['tight_fan'])
    for name in ('last','back'):
        slots=len(g)*step
        k=np.full(len(width),m,dtype=int)
        for j,a in enumerate(g[::-1]):
            take=min(N-m,slots) if (j==0 or name=='back')else (slots+len(g)-j-1)//(len(g)-j)
            k[a]+=take;slots-=take
        assert slots==0 and k[-1]==N
        rows[name]=k.tolist()
    for n,x in rows.items():assert min(x)>=m and max(x)<=N and int(np.dot(x,price))==B*min(price),n
    rows['duplicate']=rows['reader'];rows['full']=[N]*len(width)
    return rows,B*min(price)
if __name__=='__main__':
    import zipfile
    records={}
    for t in 'NMBE':
        e=json.loads(Path('results/Price'+('Fix' if t=='B'else '')+t+'.json').read_bytes())
        records[t]=e['attestation']['env']
        for N in range(240,290):z,b=choices(e['env']['prior'],e['env']['policy']['measures'],N,(N+15)//16)
        g=e['env']['prior']['sources']['global']
        print(t,[(s,np.array(z[s])[g].tolist())for s in ('equal','reader','linear','last','back')])
    old=Path('../R5')
    data={p.name:digest(p)for p in [old/k/(z+suffix) for k,z in [('Doc_holdout','doc_fresh96'),('ChartQA_holdout','chart_fresh192')]for suffix in ('.json','.zip')]}
    def pixels(filename):
        with zipfile.ZipFile(filename)as z:return {q['sha']for q in json.loads(z.read('index.json'))}
    assert not (pixels(old/'ChartQA_holdout/chart_fresh192.zip') & pixels('Chart_test/chart_test96.zip'))
    item=dict(env=records,inputs=data,source=digest(__file__),solver=digest('tight_plan.py'),protocol=digest('迁移确认.md'))
    with open('transfer_lock.json','x',encoding='utf8')as f:json.dump(item,f,indent=1)
    print(digest('transfer_lock.json'))