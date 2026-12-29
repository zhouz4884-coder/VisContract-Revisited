"""R9 offline verification. Uses parent-level bootstrap; no server labels."""
import sys,math,os,csv
from pathlib import Path
import numpy as np
import core9 as c
from grids9 import GRIDS,validate
from functools import lru_cache
sys.path.insert(0,str(c.P.parent/'R8/Doc_dialog'))
import score_dialog as sd
S=Path('results')
extra=c.read('side_split.json')
doc=c.read('../R8/Doc_dialog/dialog96.json')
c.SPLIT['side']=extra['side']
for j in extra['side']:
    rowj=extra['parents'][str(j)]
    assert doc[j]['sha']==rowj['sha']
    c.SPLIT['parents'][str(j)]=dict(**rowj,ids=[v['id']for v in doc[j]['qs']])
def write(d,k,rows):
    assert rows
    f=d/(k+'.csv')
    with f.open('x',encoding='utf-8-sig',newline='')as out:
        w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for a in rows for k in a)))
        w.writeheader();w.writerows(rows)
@lru_cache(None)
def res(n):return np.random.default_rng(6122811).integers(n,size=(50000,n))
def interval(a,k=1,name='mean'):
    v=np.array(a,float);assert v.ndim==1 and np.isfinite(v).all()
    lo,hi,lb,ub=np.quantile(v[res(len(a))].mean(1),[.025,.975,.025/k,1-.025/k])
    return {name:v.mean(),name+'_lo':lo,name+'_hi':hi,name+'_family_lo':lb,name+'_family_hi':ub}
def paired(x,name='delta',k=1):
    a=np.array(x,float)
    return {**interval(a,k,name),'gain':int((a>1.e-8).sum()),'hurt':int((a< -1.e-8).sum()),'ties':int((abs(a)<=1.e-8).sum())}
def row(tag,j):return c.read(S/tag/f'i{j:04d}.json')
def quality(q,y):return [100*sd.score_id(a,y[b]['text'])for a,b in zip(q,['first','own'])]
def check_packet(rec,meta,k):
    a=rec['storage'][k];b=meta['files'][k]
    assert a['sha']==b['sha']and a['bytes']==b['bytes'] and b['layout']==k
def replay(tag,write_tag):
    env=c.read(S/tag/'env.json'); assert env['from_hash']==c.digest(S/write_tag/'env.json')
    ids=c.SPLIT[env['split_name']];plans=env['plans'];price=env['prior']
    out=[];allval={};size=0
    for j,i in enumerate(ids):
        q=row(tag,j);orig=row(write_tag,j+12 if write_tag=='Truth'else j)
        assert orig['index']==i==q['index'] and orig['src']==q['src']==c.SPLIT['parents'][str(i)]['sha']
        assert q['qids']==c.SPLIT['parents'][str(i)]['ids']
        for k,v in q['storage'].items():check_packet(q,orig,k);size+=v['bytes']
        assert set(q['storage'])==set(q['answers'])=={c.identity(p)for p in plans.values()}
        for name,p in plans.items():
            k=c.identity(p);a=q['answers'][k];solo=q['checks'].get(k)
            assert q['storage'][k]['bytes']==c.bill(price,p,q['N'],q['s'])
            vals=quality(q['qids'],a)
            u=min(vals);s=quality(q['qids'],solo)if solo else None
            chk=bool(solo and all(solo[x]==a[x]for x in ('first','own')))
            r=dict(method=name,key=k,page=i,bytes=q['storage'][k]['bytes'],sha=q['storage'][k]['sha'],cap=c.units(price['price'],p),
                   first=vals[0],second=vals[1],batch=u,U=min(s)if solo else None,one=s[0]if s else None,two=s[1]if s else None,
                   same=chk if solo else None)
            out.append(r);allval.setdefault(name,[]).append(r)
    print(tag,len(q['answers']),len(ids),size)
    return plans,out,allval
def values(bank,k,field='U'):
    a=np.array([x[field]for x in bank[k]],float);assert np.isfinite(a).all();return a
def series(data,field):return np.array([np.mean([x[field]for x in page])for page in data])
def triangle(d,solo=False):
    validate();f=S/'Forecast';lock=c.read(f/'forecast.lock.json')
    assert len(lock['hashes'])==38 and all(c.digest(f/k)==v for k,v in lock['hashes'].items())
    assert c.read(S/'Truth'/'env.json')['forecast']==c.digest(f/'forecast.lock.json')
    g,records,grid=replay('GridRead','Truth');write(d,'grid_tasks',records)
    scores=[];means=[];direction=[];comp=[];arms=[];modes=[]
    if solo:
        main,items,by=replay('MainSolo','PutMain');write(d,'main_tasks',items)
        for n in ('N','C','X','D','W'):
            for i,b in enumerate(('00','10','01','11')):
                a=n+b;r=n+str(i)
                assert g[a]==main[r]
                assert all(x['sha']==y['sha'] for x,y in zip(grid[a],by[r]))
        modes.append(('solo',by,'U'))
    modes.append(('batch',grid,'batch'))
    allrows=[(row('Forecast',i),row('Truth',i))for i in range(36)]
    for k,table in GRIDS.items():
        agg={}
        for part,start,n in [('cal',0,12),('dev',12,24)]:
            t=[]
            for a,b in allrows[start:start+n]:
                assert a['idx']==b['index']and a['src']==b['src']and len(a['turns'])==len(b['turns'])
                page=[]
                for it,(x,y)in enumerate(zip(a['turns'],b['turns'])):
                    assert x['history']==y['history'] and all(y['logits'][j]==h for j,h in x['predicted'].items())
                    assert c.identity(table[-1])not in x['predicted']
                    p=x['rows'][k];z=y['rows'][k]
                    assert abs(z['g1']-p['g1_CG']-z['R'])<1.e-8
                    terms={a:z[a]for a in ['g0','g1','gamma','G','R']}
                    terms.update({a:p[a] for a in ['g1_CG','g1_CH','g1_CH_all','R_later','R_all','F_cross','P_cross','lost_d','lost_e']})
                    for key in ['later','all']:
                        terms['gain_'+key]=z['compare'][key]['absolute_residual_gain'];terms['cos_'+key]=z['compare'][key]['cosine']
                    terms['absR']=abs(z['R']);terms['absG']=abs(z['G'])
                    scores.append(dict(name=k,split=part,idx=a['idx'],turn=it,**terms));page.append(terms)
                t.append(page)
            agg[part]={n:series(t,n)for n in page[0]}
            r=dict(name=k,split=part,n=n)
            for key,x in agg[part].items():
                if key in ('g0','g1','G','R','gain_later','gain_all'):r.update(interval(x,2,key))
                else:r[key]=x.mean()
            means.append(r)
            for key in ['g1_CH','g1_CH_all']:
                v=agg[part];base=v['g1_CG']<0;choice=v[key]<0;ideal=v['g1']<0
                direction.append(dict(name=k,split=part,predictor=key,n=n,corrected=sum((choice==ideal)&(base!=ideal)),harm=sum((choice!=ideal)&(base==ideal)),
                                      same=sum(choice==base),acc_cg=(base==ideal).mean(),acc=(choice==ideal).mean(),netkl=np.mean((base*1.-choice*1.)*v['g1'])))
        for mode,store,col in modes:
            if mode=='solo'and k+'0'not in store:continue
            names=[k+b for b in (('00','10','01','11')if mode=='batch'else tuple('0123'))]
            Y=np.array([values(store,b,col)for b in names]);s=[np.mean([x['bytes']for x in store[a]])for a in names]
            assert s[0]==s[1]and s[2]==s[3]
            arms.append(dict(name=k,mode=mode,b0=s[0],b1=s[2],**{'U'+str(j):y.mean()for j,y in enumerate(Y)},**interval(Y[1]-Y[0],2,'delta0'),**interval(Y[3]-Y[2],2,'delta1')))
            cg=int(agg['cal']['g1_CG'].mean()<0)
            for h in ['g0','g1_CG','g1_CH','g1_CH_all','g1']:
                act=int(agg['cal'][h].mean()<0)
                gap=Y[2+act]-Y[2+cg]
                comp.append(dict(name=k,mode=mode,predictor=h,act=act,cal=agg['cal'][h].mean(),dev=agg['dev']['g1'].mean(),
                        diff_vs_CG=act!=cg,correct=act==int(agg['dev']['g1'].mean()<0),selected_U=Y[2+act].mean(),**paired(gap)))
    for k,r in zip(('fixed','grid','direction','autonomous','choice'),(scores,means,direction,arms,comp)):write(d,k,r)


def methods(d,cap):
    plans,r,store=replay('Read'+cap,'Put'+cap)
    h=S/'SearchB'/('c'+cap)
    sr=c.read(h/'final.json')
    assert plans==sr['selected']
    df=c.read(h/'pool.lock.json')
    ids={}
    for i in sorted(h.glob('eval*.json')):
        e=c.read(i);assert c.identity(e['layout'])==e['identity']
        assert abs(np.mean(e['values'])-e['loss'])<1.e-8
        ids[e['identity']]=e
    assert len(ids)==len(sr['order'])and list(ids)==sr['order']
    write(d,'tasks'+cap,r)
    summary=[];vs=[];unique={}
    for k,q in plans.items():
        hid=c.identity(q);v=values(store,k)
        T=ids[hid]
        assert T['loss']==sr['actual'][hid]
        a=summary
        a.append(dict(name=k,bits=int(cap)/36,layout=hid,alias=unique.setdefault(hid,k),n=len(v),q1=values(store,k,'one').mean(),
            q2=values(store,k,'two').mean(),**interval(v,1,'U'),batch=values(store,k,'batch').mean(),
            same=values(store,k,'same').sum(),bytes=values(store,k,'bytes').mean(),cal=T['loss'],visit=T['index']+1,phase=T['phase']))
        assert np.all(values(store,k,'bytes')==values(store,'C0','bytes'))
    write(d,'methods'+cap,summary)
    direct=['CH','CG','CC','CF','C0','CP','CS_best','CS_round1','CC2','CC2_K','CCmix']
    for k in direct:
        if k not in plans:continue
        for u in direct+['old_read','CS_seconds_1.0','CS_seconds_0.5','CS_small']:
            if u not in plans or u==k:continue
            changed=[j for j,(v,w)in enumerate(zip(plans[k],plans[u]))if v!=w]
            vs.append(dict(left=k,right=u,n=len(store[k]),changes=len(changed),src=','.join(map(str,changed)),
                  delta_KL=sr['actual'][c.identity(plans[k])]-sr['actual'][c.identity(plans[u])],
                  **paired(values(store,k)-values(store,u),k=len(direct))))
    write(d,'versus'+cap,vs)
    if cap=='54':
        _,_,main=replay('MainSolo','PutMain')
        grid=[values(main,k)for k in ('CC','CC2_K','Flip','CC2')]
        for k in ('CC','CC2','CC2_K'):
            assert all(x['sha']==y['sha']for x,y in zip(store[k],main[k]))
            assert np.array_equal(values(main,k),values(store,k))
        a,b,q,z=grid
        write(d,'bridge',[dict(name=n,**paired(u,k=5))for n,u in zip(['A','B','A_given_B','B_given_A','interaction'],[b-a,q-a,z-q,z-b,z-q-b+a])])
def transport(d,jobs):
    comp=[];rows=[];tests=[]
    for suffix in jobs:
        name=('TV'if (S/('TV'+suffix)/'lock.json').exists()else 'TT')+suffix;ref=S/('TP'+suffix)
        assert c.digest(ref/'lock.json')==c.read(S/name/'env.json')['record']
        raw=[c.read(f)for f in sorted((S/name).glob('i*.json'))]
        for k in ('N','X'):
            data=[[(it[k])for it in r['turns']]for r in raw]
            for path in ['early','q','late','raw']:
                u={key:np.array([np.mean([z['controls'][path][key]for z in a])for a in data])for key in ['R','G','g0','g1','fb']}
                tests.append(dict(corpus=suffix,table=k,lock=path,n=len(data),**interval(u['R'],3,'R'),G=u['G'].mean(),g0=u['g0'].mean(),g1=u['g1'].mean(),feedback=u['fb'].mean()))
            for label in data[0][0]['pred']:
                found=harm=0;pred=[];gains=[]
                for page in data:
                    value=np.mean([t['pred'][label]for t in page]);pred.append(value)
                    gains.append(np.mean([abs(t['controls']['raw']['R'])-abs(t['controls']['raw']['R']-t['pred'][label])for t in page]))
                    x=np.mean([t['CG']for t in page]);real=np.mean([t['controls']['raw']['g1']for t in page])
                    found+=int((x<0)!=(real<0)and (x+value<0)==(real<0))
                    harm+=int((x<0)==(real<0)and (x+value<0)!=(real<0))
                rows.append(dict(corpus=suffix,table=k,n=len(data),predictor=label,Rhat=np.mean(pred),corrected=found,hurt=harm,
                                **interval(gains,6,'gain')))
            for label in data[0][0]['compare']:
                for point in ['q','m','last']:
                    term=[t['compare'][label][point]for page in data for t in page]
                    dot,b,a=[np.array([r[u]for r in term])for u in ('dot','p2','t2')]
                    item=1-((a-2*dot+b)/a.clip(1.e-20));gain=(2*dot-b).sum()/a.sum()
                    cos=dot/np.sqrt(b*a).clip(1.e-20)
                    comp.append(dict(corpus=suffix,table=k,label=label,site=point,n=len(data),
                        energy=gain,reverse=(-2*dot-b).sum()/a.sum(),mean_cos=cos.mean(),norm_ratio=np.sqrt(b.sum()/a.sum()),
                        median=np.median(item),improved=int((item>0).sum()),**interval(item.reshape(-1,2).mean(1),4,'relative')))
    write(d,'transport',comp);write(d,'endpoint',rows);write(d,'path',tests)
def main():
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False)
    triangle(d,(S/'MainSolo/i0023.json').exists())
    for cap in ('54','45'):
        if (S/('Read'+cap)/'env.json').is_file():methods(d,cap)
    jobs=[k for k in ('Dev','Side','Stress','32','Float')if any((S/(a+k)/'lock.json').is_file()for a in ['TV','TT'])]
    if jobs:transport(d,jobs)
    if (S/'HoldRead/i0023.json').exists():extra_checks(d)
    if (S/'ReadPress/i0023.json').exists():pressure(d)
    print('Recomputed',len(list(d.glob('*.csv'))),'tables')



def power(a,name,seed=61228,K=4,delta=2):
    """Empirical parent-pair resampling. Power centered on +delta, not the observed effect."""
    from statistics import NormalDist
    z=NormalDist();n=np.array(a,float);sd=n.std(ddof=1)
    h=z.inv_cdf(1-.025/K);b=h+z.inv_cdf(.80);res=[]
    for count in [96,64]:
        r=dict(pair=name,effect=n.mean(),sd=sd,changed=int((abs(n)>1.e-7).sum()),count=count,K=K,target=delta)
        if sd>1.e-9:
            x=np.random.default_rng(seed).choice(n,(30000,count),replace=True).mean(1)-n.mean()
            lo,hi=np.quantile(x,[.025/K,1-.025/K])
            r.update(needed=math.ceil((b*sd/delta)**2),mde=b*sd/math.sqrt(count),width=hi-lo,
                    power_empirical=float((x+delta>hi).mean()),p_zero_change=float(np.mean(abs(n)<1.e-7)**count))
        res.append(r)
    return res
def extra_checks(d):
    q,r,side=replay('HoldRead','HoldWrite')
    _,_,dev=replay('Read54','Put54')
    _,_,main=replay('MainSolo','PutMain')
    dev['Flip']=main['Flip']
    for k in ['floor_k']:dev[k]=dev['CS_round1']
    write(d,'side_tasks',r);pairs=[];power_rows=[];stats=[]
    for phase,store in [('Dev',dev),('Side',side)]:
        f=[row('Fixed'+phase,j)for j in range(24)]
        for name,p in q.items():
            key=c.identity(p)
            kl=np.array([np.mean([s['loss'][key]for s in rec['turns']])for rec in f])
            if name not in store:continue
            assert all(k['key']==key and k['page']==z['index']for k,z in zip(store[name],f))
            if name=='C0'and phase=='Dev':
                for j,k in enumerate(f):
                    assert all(abs(r['loss'][key]-t['rows']['N']['kl'][0])<1.e-8 for r,t in zip(k['turns'],row('Truth',12+j)['turns']))
            stats.append(dict(method=name,group=phase,layout=key,U=values(store,name).mean(),batch=values(store,name,'batch').mean(),KL=kl.mean(),q1=values(store,name,'one').mean(),q2=values(store,name,'two').mean()))
        for a,b in [('CC2','CC'),('CC2','CF'),('CC2','C0'),('Flip','CC'),('CC2','CC2_K'),('Flip','CC2'),('CG','CF'),('CH','C0'),('CH','CG'),('CP','C0'),('floor_k','C0'),('floor_k','floor_v'),('floor_k','flip_4')]:
            if a not in store or b not in store:continue
            da=values(store,a)-values(store,b)
            pairs.append(dict(group=phase,left=a,right=b,**paired(da,k=6)))
            if phase=='Dev':power_rows+=power(da,a+'-'+b)
    write(d,'side_quality',stats);write(d,'side_pairs',pairs);write(d,'power',power_rows)
def pressure(d):
    q,r,store=replay('ReadPress','PutPress');write(d,'pressure_tasks',r)
    _,_,early=replay('Read45','Put45')
    rows=[]
    for a in store:
        if a in early:
            assert np.array_equal(values(store,a)[:4],values(early,a))
            assert all(x['sha']==z['sha']for x,z in zip(early[a],store[a]))
        for label,s in [('all',slice(None)),('extra',slice(4,None))]:
            z=values(store,a)[s];base=values(store,'C0')[s]
            rows.append(dict(name=a,part=label,n=len(z),layout=c.identity(q[a]),mean_bytes=values(store,a,'bytes')[s].mean(),
                  U=z.mean(),batch=values(store,a,'batch')[s].mean(),**paired(z-base,k=len(q))))
    write(d,'pressure',rows)
if __name__=='__main__':main()
