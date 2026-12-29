"""Rebuild R8-only priors from local evidence. No R9 run, search, prediction or GPU access."""
import argparse,sys,hashlib,itertools,json,math
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd

OPTIONS=list(itertools.product(range(1,6),repeat=2))
TAGS='NMBE'
CAND=['joint_rate','response','fisher','separate','content']
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def packed_sha(d):return hashlib.sha256((json.dumps(d,ensure_ascii=False,indent=1)+'\n').encode('utf8')).hexdigest()
def payload(w,a):return sum(x*sum(t) for x,t in zip(w,a,strict=True))
def dp(w,fee,loss,flip=False):
    # Adjacent tied actions with the same total number of bits are retained in opposite orders in the two solves.
    states={0:(0.,())}
    for width,row in zip(w,loss,strict=True):
        menu={}
        for j in (reversed(range(25))if flip else range(25)):
            cost=width*sum(OPTIONS[j])
            if cost not in menu or row[j]<menu[cost][0]:menu[cost]=(float(row[j]),OPTIONS[j])
        nxt={}
        for b,(v,old) in states.items():
            for cost,(u,opt) in menu.items():
                x=b+cost
                if x<=fee:
                    val=(v+u,old+(opt,))
                    if x not in nxt or val<nxt[x]:nxt[x]=val
        states=nxt
    ans=[list(x)for x in states[fee][1]]
    assert payload(w,ans)==fee
    return ans
def pack_stats(df):
    by=df.groupby(['tag','name']).u.mean().unstack()
    return dict(n=df.image.nunique(),checkpoints=by.index.tolist(),averages=by.mean(0).to_dict(),by_model=by.T.to_dict())
def task(name,t,obj,metric,R):
    x=pd.read_csv(R/f'{name}{t}_scores.csv')
    assert x['tag'].eq(t).all() and x['index'].nunique()==x.image.nunique()==96
    assert not x.duplicated(['index','name']).any() and len(obj['items'])==96
    assert np.allclose(np.minimum(x['first'],x['own']),x.u)
    assert np.allclose(((x['first']==100)&(x['own']==100))*100,x.both)
    for k,a in enumerate(obj['items']):
        y=x[x['index']==k];assert k==a['index'] and y.image.eq(a['src']).all()
        assert set(y.name)==set(a['answers'])-{'dup','repeat'}
        for rec in y.itertuples():
            z=a['answers'][rec.name]
            u,v=[100*metric(key,z[f].get('y',z[f])['text'])for key,f in zip(a['qids'],('first','own'),strict=True)]
            assert np.allclose([u,v,min(u,v)],[rec.first,rec.own,rec.u])
            if name=='Low':
                f=a['storage'][rec.name]
                assert int(rec.total)==f['bytes']and int(rec.charge)==f['charge']
    return x
def controls(hist,tariff):
    f=hist['env']['fit'];r=hist['env']['prior']
    w=[x//min(r['price'])for x in r['price']];owner=np.array(r['owner'])
    src=r['sources']['global'][-1]
    cal=f['cal'];assert len(cal)==12 and all(1<=u['T']<=4 for u in cal)
    assert f['origin']==tariff['attestation']['env']==packed_sha(tariff['env'])
    assert all((a['src'],a['qid'])==(b['src'],b['qid']) for a,b in zip(tariff['env']['cal'],cal,strict=True))
    probes=np.array([np.array(u['probe'])/math.sqrt(2*u['T']) for u in cal])
    assert probes.shape==(12,r['n'],8,25)
    bysrc=lambda x:np.stack([x[:,owner==i].sum(1) for i in range(len(w))],1)
    fisher=(bysrc(probes)**2).mean(2)
    J=np.array(tariff['env']['policy']['measures']['joint'])
    total=bysrc(np.array([u['total']for u in cal])).mean(0)
    joint=J[:,None]*np.array([4.**(-a)+4.**(-b)for a,b in OPTIONS])[None,:]
    response=J[:,None]*total[:,1:]/np.maximum(total[:,:1],1e-12)
    for name,cost in [('joint_rate',joint),('response',response),('fisher',fisher.mean(0))]:
        assert np.allclose(cost,f['risks'][name],rtol=1e-7,atol=1e-12),name
        assert dp(w,sum(w)*4,cost)==f['layouts'][name],name
    fee=3*sum(w);layout=dp(w,fee,joint);reversed_layout=dp(w,fee,joint,True)
    masses=fisher.sum((1,2));shares=masses/masses.sum();big=np.argsort(-shares)[:2]
    stability={}
    for volume in (fee,4*sum(w)):
        ref=dp(w,volume,fisher.mean(0));counts={}
        for k in [1,2]:
            full=hot=0
            for rem in itertools.combinations(range(len(cal)),k):
                alt=dp(w,volume,np.delete(fisher,rem,axis=0).mean(0))
                full+=alt!=ref;hot+=alt[src]!=ref[src]
            counts[str(k)]={'n':math.comb(12,k),'changed':full,'source_changed':hot}
        stability[str(volume)]=dict(anchor=ref,loo=counts)
    uniform=fisher[:,:,OPTIONS.index((2,2))].sum(1)
    uniform/=uniform.sum()
    ans=dict(widths=w,source=src,net_150=layout,symmetric=all(i==j for i,j in layout),reversed_same=layout==reversed_layout,
         u22_max_share=float(uniform.max()),u22_top_two=float(np.sort(uniform)[-2:].sum()),
         nK1_2bit=sum(k==1 for k,v in f['layouts']['joint_rate']),
         max_page_zero_based=int(big[0]),page_shares=shares.tolist(),max_share=float(shares[big[0]]),top_two=float(shares[big].sum()),fisher=stability)
    if r['tag']=='B':
        ans['costs_B']={str(v):dict(joint=dp(w,v,joint),response=dp(w,v,response))for v in (50,54,58)}
        for g in ('N','X','C','bridge'):
            cells={}
            for i,j in itertools.product(range(2),repeat=2):
                a=[[1,1]for _ in w]
                a[9]=[1,1] if g=='bridge' or (g=='C' and j)else [2,2]
                a[12],a[13]=(([2,2],[1,1])if g=='X'else([2,1],[2,1]))if i else ([1,1],[2,2])
                a[14]=([[5,3],[3,5]] if g=='X'else [[4,4],[5,5]])[j]
                if g=='bridge':a[14]=[4,4]
                if g=='bridge' and j:continue
                fee=payload(w,a)
                assert fee=={'N':54+4*j,'X':54,'C':54,'bridge':50}[g]
                cells[str(i)+str(j)]=dict(layout=a,fee=fee,net=fee/(2*sum(w)))
            ans[g]=cells
        ans['natural_anchor_checks']=[
            ans['N'][ij]['layout']==ans['costs_B'][cap][method]for ij,cap,method in
            [('00','54','joint'),('01','58','joint'),('10','54','response')]]
    return ans
def path_stats(obj,bank,R):
    env=obj['env'];owner=np.array(env['prior']['owner'])
    ids=np.where(owner==14)[0];assert list(ids)==[14,19,24,29,34]
    names=env['names'][1:];measures=env['metrics'];data=[]
    expected={'cal':[16,16],'qcredit':[6,6],'qu33':[3,3]}
    for r,b in zip(obj['items'],bank['items'],strict=True):
        assert r['src']==b['src'] and r['qids']==b['qids']
        for k in names:assert b['config'][k][14]==[b['N']]+expected[k]
        for turn in ('first','fixed'):
            vals=np.array(r['results'][turn]['values'])[ids].mean(0)
            for k,v in zip(names,vals,strict=True):
                data.append(dict(index=r['index'],history=turn,name=k,**dict(zip(measures,v))))
    y=pd.DataFrame(data).sort_values(['index','history','name'])
    z=pd.read_csv(R/'PathB_scores.csv').query('region=="shared"').sort_values(['index','history','name'])
    assert np.allclose(y[measures],z[measures])
    return y.groupby('name')[['total','query','support','key','value','alpha']].mean().T.to_dict()

def sizes(get):
    write,read0,time,pj,bank=[get(k)['items']for k in ('TinyWrite','TinyRead','KVBench','PJBuildB','BankB')]
    rows=[]
    for i,(a,b,c,p)in enumerate(zip(write,read0,time,pj,strict=True)):
        k=bank[i]
        assert all(v['index']==i and v['src']==a['src'] for v in (b,c,p,k))
        n=a['N'];assert p['N']==k['N']==n
        assert b['records']['joint_rate']['bytes']==a['records']['joint_rate']['bytes']
        assert c['records']['qu33']['bytes']==k['storage']['qu33']['bytes']
        assert b['records']['projection']['bytes']==p['bytes']
        pcount=2*256*18
        r2=b['records']['joint_rate']['bytes'];r3=c['records']['qu33']['bytes']
        fixed=r2-n*pcount*2/8
        assert fixed==r3-n*pcount*3/8
        row=dict(index=i,n=n,at2=r2,at3=r3,F=fixed,project=p['bytes'],
            estimate150=fixed+n*pcount*1.5/8,estimate125=fixed+n*pcount*1.25/8,
            threshold=8*(p['bytes']-fixed)/(n*pcount))
        rows.append(row)
    assert len(rows)==24
    f=pd.DataFrame(rows);v=f.mean().to_dict()
    return dict(n=len(rows),means=v,rows=rows,saving150=100*(1-v['estimate150']/v['project']),
                saving125=100*(1-v['estimate125']/v['project']),break_even=8*(v['project']-v['F'])/(v['n']*9216))
def run(root):
    root=Path(root).resolve();V=root if (root/'R8').exists()else root/'VisContract_再研究'
    R=V/'R8/results';sys.path.insert(0,str(V/'R8/Doc_dialog'))
    import score_dialog,score_reserve
    sys.path[:0]=[str(V/'R6/Doc_test'),str(V/'R8/Grounded')]
    import score_r6doc,score_gqa
    hashes={}
    def get(key):
        file=R/(key+'.json');hashes[key]=sha(file);d=read(file)
        assert packed_sha(d['env'])==d['attestation']['env'],key
        assert [packed_sha(q)for q in d['items']]==d['attestation']['items'],key
        return d
    panels={name:[] for name in ['Low','Talk','Carry']}
    controls_by={}
    ring=read(V/'R5/Doc_ring/doc_ring96.json')[:12]
    for t in TAGS:
        for name in panels:
            data=get(name+t)
            scorer=score_dialog.score_id if name=='Talk'else score_reserve.score_id
            panels[name].append(task(name,t,data,scorer,R))
            if name!='Low':continue
            env=data['env'];fit=env['fit']
            assert [(x['src'],x['qid'])for x in fit['cal']]==[(x['sha'],x['qs'][0]['id'])for x in ring]
            tariff=read(V/'R6/results'/('Price'+('Fix'if t=='B'else '')+t+'.json'))
            a=controls(data,tariff)
            a.update(version=env['version'],torch=env['torch'],N=sorted(set(v['N']for v in data['items'])))
            controls_by[t]=a
            if t=='B':
                path=path_stats(get('PathB'),get('BankB'),R)
    frames={name:pd.concat(tabs,ignore_index=True)for name,tabs in panels.items()}
    for name,f in frames.items():
        assert len(f[['index','image']].drop_duplicates())==96
    low,carry,talk=map(frames.get,('Low','Carry','Talk'))
    assert set(low.image)==set(carry.image) and set(low.image).isdisjoint(talk.image)
    assert not set(q['sha']for q in ring)&(set(low.image)|set(talk.image))
    L=low.pivot(index=['tag','index'],columns='name',values='u')
    C=carry.pivot(index=['tag','index'],columns='name',values='u')
    T=talk.pivot(index=['tag','index'],columns='name',values='u')
    fixed=L[CAND].groupby('tag').mean()
    oracle=dict(methods=CAND,reference=L.joint_rate.mean(),per_model=fixed.max(1).mean(),
                free_per_model_page=L[CAND].max(1).mean(),same_policy_per_page=L[CAND].groupby('index').mean().max(1).mean(),
                single_method=L[CAND].mean(0).max(),chosen_model=fixed.idxmax(axis=1).to_dict(),
                wider_per_model_page=L.drop(columns=['full','cal','global_weight']).max(1).mean())
    for k in ('per_model','free_per_model_page','same_policy_per_page','single_method','wider_per_model_page'):
        oracle[k+'_gain']=oracle[k]-oracle['reference']
    losses=low.pivot(index=['tag','index'],columns='name',values='total')
    assert (losses.joint_rate==losses.u22).all()and (losses.joint_rate>=losses.cal).all()
    examples={}
    for k,cmp,left,right in [('rescue',L,'joint_rate','u22'),('worse',L,'joint_rate','u22'),
            ('surprise',L,'joint_rate','full'),('carry',C,'joint','read'),('qcredit',T,'qcredit','full')]:
        diff=cmp[left]-cmp[right];p=diff.idxmin()if k in ('worse','carry')else diff.idxmax()
        examples[k]=dict(label=p[0],index=int(p[1]),left=left,right=right,
                         scores=[float(cmp.loc[p,left]),float(cmp.loc[p,right])],delta=float(diff[p]))
    B=L.loc['B'];power={}
    for op in ('fisher','response'):
        diff=B.joint_rate-B[op];n=len(diff);sd=diff.std(ddof=1)
        z=NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(.80)
        power[op]=dict(n=n,sd=sd,nonzero=int((diff.abs()>1e-8).sum()),mde=z*sd/math.sqrt(n),
                      plan2=math.ceil((z*sd/2)**2),mean=diff.mean())
    drift={}
    for t in ('N','B'):
        x=get('Drift'+t);assert x['env']['rank']==8
        tbl=pd.read_csv(R/'DriftAudit'/('Drift'+t+'_scores.csv'))
        assert len(tbl)==96 and tbl.image.tolist()==[z['src']for z in x['items']]
        for k in ['full','joint','fit','temp','last','oracle_q','oracle_m']:
            assert np.allclose(tbl[k],[100*score_r6doc.score_id(r['qid'],r['answers'][k]['text'])for r in x['items']])
        drift[t]=tbl[['full','joint','fit','temp','last','oracle_q','oracle_m','kl_joint','kl_fit']].mean().to_dict()
    f=pd.read_csv(R/'Object_all.csv')
    assert set(f.tag)==set('BN')
    for t in 'BN':
        o=get('Object'+t)
        assert [v['src']for v in o['items']]==f[(f.tag==t)&(f.arm=='full')].sort_values('index').image.tolist()
        for arm in ('full','blind'):
            vals=f[(f.tag==t)&(f.arm==arm)].sort_values('index')
            for k,ix in [('first',0),('own',1),('reset',1)]:
                assert np.allclose(vals[k],[100*score_gqa.score_id(v['qids'][ix],v['answers'][k][arm]['text'])for v in o['items']])
    obj=f[f.same==0]
    assert obj.image.nunique()==48 and obj.groupby(['image','arm']).size().eq(2).all() and np.allclose(obj.u,np.minimum(obj['first'],obj.own))
    gqa=obj.groupby(['image','arm'])[['u','avg','first','own','reset','both']].mean().groupby('arm').mean().T.to_dict()
    short=losses.joint_rate-losses.cal
    baseline={}
    for folder in ['prior_kit','plans']:
        f=V/'R9'/folder
        if not (f/'decision.json').exists():continue
        q=read(f/'decision.json');p=read(f/'calibration_plans.json')
        ok=all(q['pairs']['x'+ij[0]+'_v'+ij[1]]==a['layout']for ij,a in controls_by['B']['X'].items())
        same=all(p[k]['sha256']==hashes['Low'+k] and p[k]['budget']['1.5']['pairs']['joint_rate']==controls_by[k]['net_150']for k in TAGS)
        baseline[folder]=dict(same_X=ok,same_joint150=same)
    return dict(model_set=list(TAGS),supplied=baseline,task={k:pack_stats(v)for k,v in frames.items()},five=oracle,
             low_gap={k:(L.joint_rate-L[k]).mean()for k in L},carry_gap={k:(C.joint-C[k]).mean()for k in C},
             price_delta=dict(mean=short.mean(),max=int(short.max()),same=int((short==0).sum()),count=len(short)),
             examples=examples,power_B=power,drift=drift,GQA_different=gqa,B_path=path,models=controls_by,
             projected=sizes(get),evidence_sha=hashes)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out',type=Path)
    a=ap.parse_args();report=run(a.repo)
    text=json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False,
        default=lambda v:v.item() if hasattr(v,'item')else str(v))+'\n'
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        if a.out.exists():assert a.out.read_bytes()==text.encode('utf8'),'refuse to alter a different receipt'
        else:
            with a.out.open('xb')as f:f.write(text.encode('utf8'))
    else:print(text,end='')

