"""Compare a common rule on seven fixed hybrid models; the only resampling unit is the page."""
import sys,json,math
import pandas as pd,numpy as np
from score import P,R,get,digest,tab,put
folder=P.parent/'R5'/'Doc_holdout'
sys.path.insert(0,str(folder))
import score_freshdoc as doc
def rows(tag):
    shared=tag in 'NMBE';name=('General'if shared else 'Edge')+tag
    f=get(name);info=f['env'];v=info['prior']
    assert bool(v['shared'])==shared
    assert info['lock']==digest(P/'transfer_lock.json')
    if not shared:
        assert info['origin']==get('Price'+tag)['attestation']['env']
        assert info['protocol']==digest(P/'末位反证.md')and info['script']==digest(P/'endpoint.py') and info['engine']==digest(P/'engine4.py')
    meta=json.loads((folder/'doc_fresh96.json').read_bytes())
    assert len(f['items'])==(192 if shared else 96)
    glob=v['sources']['global'];g=len(glob);price=v['price'];n=len(price)
    assert len({price[j]for j in glob})==1
    records=[]
    for j,(q,e) in enumerate(zip(meta,f['items'])):
        assert e['src']==q['sha']and e['qid']==q['qs'][0]['id'] and e['index']==j
        a=e['inputs'];N,m=a['n'],a['m'];assert m==(N+15)//16 and a['length']+24<v['window']
        step=(N-m)//2;extra=step*g
        # Independent formula: exact quotient/remainder on all non-terminal global writers.
        u,rem=divmod(extra-(N-m),g-1)
        use={k:[m]*n for k in ('equal','last','back')}
        for r,i in enumerate(glob):
            use['equal'][i]+=step
            use['back'][i]+=max(0,min(N-m,extra-(N-m)*(g-1-r)))
            use['last'][i]+=(N-m if r==g-1 else u+int(r>=g-1-rem))
        for k,x in use.items():assert x==e['rows'][k],(tag,j,k)
        pred=e['answers'];fee=e['bill'];assert fee==m*sum(price)+extra*price[glob[-1]]
        x=dict(tag=tag,index=j,shared=int(shared),image=e['src'],qid=e['qid'],fee=fee,dense=N*sum(price))
        for key in ('equal','last','back','joint','uniform','full'):
            s=e['rows'][key];assert min(s)>=m and max(s)<=N
            assert int(np.dot(s,price))==(x['dense']if key=='full'else fee)
            x[key]=doc.score_id(e['qid'],pred[key]['text'])*100
            x['cut_'+key]=int(not pred[key]['eos'])
        if e['native']:x['native']=int(e['native']==pred['full'])
        assert e['duplicate']
        if not shared:
            assert pred['last']==pred['repeat']
            x['previous']=doc.score_id(e['qid'],pred['previous']['text'])*100
        records.append(x)
    return pd.DataFrame(records)
def report():
    total=[];records=[]
    for k in 'NMBEGKA':
        f=rows(k);assert len(f)==f.image.nunique()==96 and f.native.count()==8
        total.append(f)
        a=dict(tag=k,ratio=100*f.fee.sum()/f.dense.sum(),checked=int(f.native.count()),same=int(f.native.sum()))
        for name in ('full','equal','last','back','joint','uniform','previous'):
            if name in f:a[name]=float(f[name].mean())
        for test in ('last','back'):
            diff=f[test]-f.equal
            tab(a,test+'_equal',diff,4 if k in 'NMBE'else 3)
            limit=(f.cut_equal+f['cut_'+test])>0
            a['limit_'+test]=int(limit.sum())
            a['dropcut_'+test]=float(diff[~limit].mean())
        records.append(a)
    a=pd.DataFrame(records)
    a.to_csv(R/'endpoint.csv',index=False)
    print(a[['tag','ratio','full','equal','last','back','joint','last_equal','last_equal_family_lo','last_equal_family_hi','same']].round(2).to_string(index=False))
    t=pd.concat(total,ignore_index=True);assert t.groupby('image').size().eq(7).all()
    t.to_csv(R/'endpoint_details.csv',index=False)
    body=[]
    for test in ['last','back']:
        h=t.pivot(index='index',columns='tag',values=test)-t.pivot(index='index',columns='tag',values='equal')
        shared=h[list('NMBE')].mean(axis=1);plain=h[list('GKA')].mean(axis=1)
        z=dict(test=test,n=96)
        for name,delta in [('shared',shared),('plain',plain),('difference',shared-plain),
                           ('within_google',shared-h.G),('within_width',h[['N','M']].mean(axis=1)-plain)]:
            tab(z,name,delta.values,1)
        body.append(z)
        print(test,{n:round(z[n],2)for n in ('shared','plain','difference','difference_lo','difference_hi','within_google','within_width')})
    put('endpoint_paired',body)
if __name__=='__main__':report()