"""Read-only independent audit of packed R7 receipts and generated predictions.
No import of file_score.py, strategy code, or existing score tables. No server access.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
from pathlib import Path
import sys, json, hashlib, math, io, zipfile
from collections import defaultdict,Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq

OUT=Path(__file__).resolve().parent
P=OUT.parents[1];R=P/'results';D=P/'Doc_new';PR=P.parent/'R6'
sys.path.insert(0,str(D))
import score_new as original_metric
RAW=SHA=lambda b:hashlib.sha256(b).hexdigest()
def H(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def dumped(data):return SHA((json.dumps(data,ensure_ascii=False,indent=1)+'\n').encode('utf8'))
def enc(data):return (json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode()
def dist(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]
def canonical(s):return ' '.join(s.casefold().split())
@lru_cache(None)
def score(key,text):
    refs=[canonical(z)for z in answers[key]]
    a=canonical(text)
    top=max([1.-dist(a,b)/max(len(a),len(b),1) for b in refs])
    value=top if top>.5 else 0.
    assert abs(value-original_metric.score_id(key,text))<1e-12
    return value*100
def check_image(b):
    with Image.open(io.BytesIO(b))as im:
        rgb=SHA(im.convert('RGB').tobytes())
        raw=np.array(im.convert('L').resize((9,8)))
        z=raw[:,:-1]>raw[:,1:]
        d=int.from_bytes(np.packbits(z.ravel(),bitorder='little').tobytes(),'little')
    return SHA(b),rgb,d
def dmin(a,b):return min((x^y).bit_count()for x in a for y in b)
def dataset():
    assert H(P/'physical_lock.json')=='697b2b387b6f8214a3f5353ca92daa52af92f4b99e34260f4e98f7941cdbd4e3'
    for n,s in lock.items():assert H(P/n)==s,n
    panel=read(D/'selection.lock')
    assert H(D/'selection.lock')=='5875f6f6aa84464938ed66d8c07a58c1c912e536ee7f33540aa28f3949e72511'
    # Recheck eligibility ranking and all original exclusion guards before scoring.
    assert original_metric.p.plan()==panel
    meta=panel['selected']
    assert [a['rank']for a in meta]==[i for i in range(1,98) if i!=41]
    assert panel['rejected']==[[41,'sha']]
    shard=D/panel['parquet'];assert H(shard)==panel['sha256']
    pf=pq.ParquetFile(shard)
    raw=pf.read(columns=['questionId','ucsf_document_id','docId','question','answers','data_split']).take([a['row'] for a in meta]).to_pylist()
    hist=PR.parent/'R5'/'Doc_holdout'/'train-00010-of-00012.parquet'
    oldrows=pq.ParquetFile(hist).read(columns=['questionId','ucsf_document_id','docId']).to_pylist()
    oldq={str(v['questionId']):v for v in oldrows}
    old,now=defaultdict(set),defaultdict(set)
    old_questions=set()
    for p,h in panel['old_zips'].items():
        zpath=P.parent/p
        assert H(zpath)==h
        with zipfile.ZipFile(zpath) as pack:
            ids=read_zip(pack)
            for r in ids:
                old_questions.add(canonical(r['qs'][0]['q']))
                k=r['qs'][0]['id'].split(':')[-1];o=oldq[k]
                old['parent'].add(SHA(o['ucsf_document_id'].encode()))
                old['qid'].add(k);old['page'].add(o['docId'])
                sha,rgb,dh=check_image(pack.read(r['id']+'.jpg'))
                assert r['sha']==sha
                old['sha'].add(sha);old['rgb'].add(rgb);old['dh'].add(dh)
    answers={}
    with zipfile.ZipFile(D/'doc_new96.zip')as pack:
        ids=read_zip(pack)
        assert read(D/'doc_new96.json')==[dict(index=i,**v)for i,v in enumerate(ids)]
        for i,(r,a,u) in enumerate(zip(ids,meta,raw,strict=True)):
            assert r['id']==str(i) and a['index']==i and u['data_split']=='train'
            qid='r7doc:'+str(u['questionId'])
            assert r['qs']==[dict(id=qid,q=u['question'])] and a['qid']==qid
            assert SHA(u['ucsf_document_id'].encode())==a['parent'] and u['docId']==a['docId']
            sha,rgb,dh=check_image(pack.read(f'{i}.jpg'))
            assert sha==r['sha']==a['sha'] and dh==a['dhash64'] and rgb==a['rgb']
            now['sha'].add(sha);now['rgb'].add(rgb);now['dh'].add(dh);now['page'].add(u['docId'])
            now['parent'].add(a['parent']);now['qid'].add(str(u['questionId']))
            answers[qid]=u['answers']
    assert len(answers)==96 and set(old)==set(now)
    assert SHA(enc(answers))=='d000449d454fec36aea0d5341ebfb112f7201a10ba7552eb3e056ddb8d83ff42'
    for k in old:assert len(old[k])==384 and len(now[k])==96 and old[k].isdisjoint(now[k]),k
    dh0=dmin(now['dh'],old['dh']); dh1=min((x^y).bit_count() for x,y in combinations(now['dh'],2))
    assert dh0==6 and dh1==3
    prompts=[canonical(r['question'])for r in raw]
    for q,x in zip(prompts,meta):
        x['seen_string']=int(q in old_questions)
        x['repeated_string']=int(prompts.count(q)>1)
    report['dataset']=dict(prior_parents=384,new_parents=96,overlap={k:0 for k in old},min_cross=dh0,min_within=dh1,
                           unique_prompts=len(set(prompts)),prompt_overlap=sum(q in old_questions for q in prompts),
                           history_dhash=panel['min_dhash']['all_guards'],source=H(shard))
    return meta,answers
def read_zip(z):
    assert len(z.namelist())==97 and not z.comment and z.testzip() is None
    assert set(z.namelist())=={'index.json'}|{f'{i}.jpg' for i in range(96)}
    idx=json.loads(z.read('index.json'))
    assert all(set(a)=={'sha','id','qs'} and len(a['qs'])==1 and set(a['qs'][0])=={'q','id'}for a in idx)
    return idx

def valid_solution(values,rows,price,m,N):
    # Exact test using the marginal gains, grouped by normalized width 1 or 2.
    # Within-group allocations are optimal iff a single equal-width exchange cannot help.
    # The sum of both optimal group values is discrete concave in the number of wide rows.
    # It is sufficient to check one wide row against two narrow ones, in both directions.
    G={};L={}
    v=[Fraction.from_float(float(c)) for c in values];assert min(v)>=0
    for w in [1,2]:
        G[w]=sorted([v[i]/(n*(n+1))for i,p in enumerate(price)if p==w for n in range(rows[i],min(N,rows[i]+2))],reverse=True)
        L[w]=sorted([v[i]/(n*(n-1))for i,p in enumerate(price)if p==w for n in range(rows[i],max(m,rows[i]-2),-1)])
        if G[w] and L[w]:assert G[w][0]<=L[w][0]
    if len(G[1])>=2 and L[2]:assert sum(G[1][:2])<=L[2][0]
    if len(L[1])>=2 and G[2]:assert G[2][0]<=sum(L[1][:2])
def validate_rows(r,rows,N,m,scores):
    prices=r['price'];S=len(prices);G=r['sources']['global'];width=[p//min(prices) for p in prices]
    u=(N+4)//5; base=[m]*S
    assert rows['flat']==[u]*S and rows['full']==[N]*S
    extra,left=divmod((u-m)*sum(width),width[G[-1]])
    assert left==0
    for name in ('equal','last','prev','back'):
        z=base.copy();idx=G[::-1]
        if name=='prev':idx[:2]=idx[1::-1]
        spend=extra
        if name=='back':
            for i in idx:z[i]+=min(spend,N-m);spend-=z[i]-m
            assert spend==0
        else:
            if name!='equal':
                z[idx[0]]=N;spend-=(N-m);idx=idx[1:]
            q,res=divmod(spend,len(idx))
            for j,num in enumerate(idx):z[num]+=q+int(j<res)
        assert rows[name]==z
    for name,sel in [('intact',G),('swap',G[:-1]+r['sources']['equal_cost'][-width[G[-1]]:])]:
        assert rows[name]==[N if i in sel else m for i in range(S)]
    for name,measure in [('writer','writer'),('read','read'),('cal','joint')]:
        valid_solution(scores[measure],rows[name],width,m,N)
    for k,q in rows.items():
        assert len(q)==S and min(q)>=m and max(q)<=N
        if k in ('full','intact','swap'):continue
        assert sum(p*z for p,z in zip(prices,q))==sum(prices)*u
    assert sorted(rows['last'])==sorted(rows['prev'])
    assert sum(prices[i]*rows['intact'][i]for i in range(S))==sum(prices[i]*rows['swap'][i]for i in range(S))

def validate(tag):
    bn='Build'+tag;cn='Check'+tag
    b=read(R/(bn+'.json'));c=read(R/(cn+'.json'))
    rec=read(P/('storage'+tag+'.json'))
    assert rec['driver']==H(P/'bank_check.py') and rec['count']==len(rec['files'])==96*13
    assert len(rec['questions'])==96
    for v in (b,c):
        assert len(v['items'])==96 and len(v['attestation']['items'])==96
        assert dumped(v['env'])==v['attestation']['env']
        assert [dumped(x)for x in v['items']]==v['attestation']['items']
    a=b['env'];env=c['env']
    assert a['key']==env['key']==tag and env['build']==b['attestation']['env']
    assert all(a[k]==env[k]for k in a.keys()&env.keys() if k!='argv')
    assert 'vision_tower'in env['removed'] and a['data']=={k:lock['Doc_new/'+k]for k in ('doc_new96.json','doc_new96.zip')}
    for k,s in [('physical','physical.py'),('protocol','选位预案.md'),('script','visual.py'),('engine','../R6/engine4.py'),('algorithm','position_plan.py'),('solver','tight_plan.py')]:
        assert a[k]==lock[s]
    assert H(PR/'predictions.json')==a['predictions']
    r=a['prior'];assert r==read(PR/'predictions.json')['methods'][tag]
    old=read(PR/'results'/('Price'+('Fix'if tag=='B'else '')+tag+'.json'))
    assert a['origin']==old['attestation']['env']==dumped(old['env']) and old['env']['prior']==r
    trained=old['env']['cal']
    assert len(trained)==12 and {v['src']for v in trained}.isdisjoint(q['sha']for q in meta)
    S=r['n']-r['shared'];G=[i for i,u in enumerate(a['layers'][:S])if u=='full_attention']
    assert G==r['sources']['global']
    owners=list(range(S))+[max(i for i in range(S)if a['layers'][i]==k)for k in a['layers'][S:]]
    assert owners==r['owner']
    price=np.array([4*r['heads']*(r['global_dim']if j in G else r['local_dim'])for j in range(S)])
    assert np.array_equal(price,r['price'])
    measures=old['env']['policy']['measures']
    read_scores=np.mean([v['read']for v in trained],0)
    assert np.allclose(measures['writer'],read_scores[:S]) and np.allclose(measures['read'],np.bincount(owners,weights=read_scores))
    assert np.allclose(measures['joint'],np.mean([v['source']for v in trained],0))
    checked=set();totals=Counter();hashmap={};index_check={};mismatch=Counter()
    for j,(v,w,q)in enumerate(zip(b['items'],c['items'],meta,strict=True)):
        key=q['qid'];x=v['inputs'];N=x['n'];m=x['m'];u=(N+4)//5
        assert v['index']==j==q['index'] and v['qid']==w['qid']==key and v['src']==q['sha']
        assert v['question']==w['question']==rec['questions'][str(j)] and w['duplicate']
        assert len(v['question'])==64 and x['seed']==0 and m==(N+15)//16
        assert x['rank']==2 and x['position']==x['end']==x['first']+N and x['shared_controls']==2*r['shared']
        assert x['length']+24<r['window'] and 0<x['length']-x['end']<65
        assert v['sim']['dup']==v['sim']['div_last'] and set(w['solo'])=={'div_flat','div_last'}
        assert v['opts']==options and set(v['storage'])==set(w['storage'])==set(w['batch'])==set(options)
        assert set(v['sim'])==set(options)|{'dup','full'}
        assert set(v['ordering'])=={'det','div'} and all(sorted(y)==list(range(N)) for y in v['ordering'].values())
        assert max(v['ordering']['det'][:16])<64
        signature=(N,dumped(v['rows']))
        if signature not in checked:
            validate_rows(r,v['rows'],N,m,measures);checked.add(signature)
        assert index_check.setdefault(N,signature)==signature
        hdr=4*(10+r['n']+3*S);common=int(x['first']*price.sum());fee=int(u*price.sum())
        coverage={};seen={}
        for name,(kind,layout,comp) in options.items():
            z=v['rows'][layout];nbytes=int(price@z);F=v['storage'][name]
            assert F['charged']==nbytes and F['bytes']==hdr+common+nbytes
            assert {k:F[k]for k in ['bytes','sha']}==w['storage'][name]
            assert rec['files'][f'{bn}/p{j:04d}/{name}.bin']==[F['sha'],F['bytes']]
            assert len(F['sha'])==64
            totals[name]+=F['bytes']
            ids=[]
            for i,k in enumerate(z):
                if kind=='ind':
                    salt='R6_mask_20261228_'+str(i+11)+'_'+v['src']
                    order=np.random.default_rng(int(SHA(salt.encode())[:16],16)).permutation(N)
                else:order=v['ordering'][kind]
                row=tuple(sorted(order[:k]))
                assert len(row)==len(set(row))==k and row[0]>=0 and row[-1]<N
                ids.append(row)
            sig=(comp,tuple(ids))
            assert seen.setdefault(sig,F['sha'])==F['sha'] and hashmap.setdefault(F['sha'],sig)==sig
            if name in ('div_last','div_flat','div_prev','div_back','ind_last','div_equal'):
                counts=np.zeros(N,int);cost=np.zeros(N,int)
                for i,row in enumerate(ids):counts[list(row)]+=1;cost[list(row)]+=price[i]
                coverage[name]=(counts,cost)
            assert (nbytes==fee) if layout not in ('swap','intact') else (nbytes>fee)
        assert v['storage']['div_intact']['bytes']==v['storage']['div_swap']['bytes']
        assert all(np.array_equal(xa,xb)for xa,xb in zip(coverage['div_last'],coverage['div_prev']))
        assert sum(coverage['div_flat'][0]>0)==u and sum(coverage['div_last'][0]>0)==N
        assert list(coverage['div_last'][0])!=list(coverage['div_flat'][0])
        full=int(price.sum()*N)
        info=dict(tag=tag,index=j,qid=key,image=q['sha'],parent=q['parent'],N=N,m=m,u=u,base_payload=full,visual=fee,
                  seen_string=q['seen_string'],repeated_string=q['repeated_string'],
                  header=hdr,fixed=common,total=fee+hdr+common,second_budget=v['storage']['div_swap']['bytes'],
                  first_tier_fraction=u/N,positions_covered_flat=u,positions_covered_last=N,
                  suffix=x['length']-x['end'],det_div_first16=len(set(v['ordering']['div'][:16])&set(v['ordering']['det'][:16])))
        for k in ('last','prev','flat','equal','back','cal','read','writer'):
            info['reads_'+k]=int(np.bincount(owners)@v['rows'][k])
        for path,y in [('single',w['solo']),('batch',w['batch']),('mask',v['sim'])]:
            for n,o in y.items():
                assert set(o)=={'ids','text','eos'} and len(o['ids'])+int(o['eos'])<=24
                assert o['eos']or len(o['ids'])==24
                info[path+'_'+n]=score(key,o['text'])
                info['trunc_'+path+'_'+n]=int(not o['eos'])
        for name in w['batch']:
            mismatch['mask_batch_'+name]+=int(w['batch'][name]!=v['sim'][name])
        for name,qout in w['solo'].items():
            mismatch['solo_batch_'+name]+=int(w['batch'][name]!=qout)
            mismatch['solo_mask_'+name]+=int(v['sim'][name]!=qout)
            mismatch['answer_delta_'+name]+=int(info['single_'+name]!=info['batch_'+name])
        if v['native'] is not None:
            mismatch['native_n']+=1
            mismatch['native_full']+=int(v['native']!=v['sim']['full'])
        raw_rows.append(info)
    assert totals==rec['totals'] and len(checked)==len(index_check)
    report['models'][tag]=dict(build_sha=H(R/(bn+'.json')),check_sha=H(R/(cn+'.json')),receipt_sha=H(P/('storage'+tag+'.json')),
                               file_count=len(rec['files']),sum_bytes=sum(totals.values()),totals=totals,shapes=sorted(index_check),
                               removed=env['removed'],mismatch=mismatch,distinct_sha=len(hashmap))
    print('verified',tag,len(rec['files']),flush=True)

lock=read(P/'physical_lock.json')
report=dict(models={},seed=7977,draws=120000)
options={'div_'+k:['div',k,0] for k in ['flat','equal','last','prev','back','cal','writer','read']}
options.update(det_flat=['det','flat',0],det_last=['det','last',0],div_intact=['div','intact',1],
               div_swap=['div','swap',1],ind_last=['ind','last',1])
raw_rows=[]

def bootstrap(d):
    draws=report['draws']
    ix=np.random.default_rng(report['seed']).integers(0,96,size=(draws,96),dtype=np.int16)
    count=np.zeros((draws,96),np.float32)
    np.add.at(count,(np.arange(draws)[:,None],ix),1.)
    del ix
    stats=[];scores=[];per=[];plans=[]
    matches=[('single','div_last','div_flat'),('mask','div_last','div_flat'),('mask','div_last','full')]
    matches.extend([('batch','div_last',k)for k in options if k not in ('div_intact','div_swap','div_last')])
    matches.extend([('batch','div_intact','div_swap'),('batch','div_cal','div_writer'),('batch','div_read','div_writer'),
                    ('batch','det_last','det_flat'),('batch','ind_last','div_back')])
    models=['N','M','B','E']
    tables={t:d[d.tag==t].set_index('index').sort_index()for t in models}
    for t,f in tables.items():
        assert list(f.index)==list(range(96))
        assert f.qid.tolist()==tables['N'].qid.tolist() and f.image.tolist()==tables['N'].image.tolist()
        assert f.parent.tolist()==tables['N'].parent.tolist() and f.parent.is_unique
        v=f.total.sum()
        plans.append(dict(tag=t,n=96,min_file=f.total.min(),median_file=f.total.median(),max_file=f.total.max(),sum_file=v,
                          visual_pct=100*f.visual.sum()/f.base_payload.sum(),
                          prefix_pct=100*v/(f.base_payload+f.fixed).sum(),swap_budget_mean=f.second_budget.mean(),
                          div_det_overlap16=f.det_div_first16.mean()))
    cols=[k for k in d if k.startswith(('single_','batch_','mask_','trunc_'))]
    avg=sum(v[cols]for v in tables.values())/4
    indexed={**tables,'mean':avg}
    for t,f in indexed.items():
        a={f'{method}_{x}-{y}':(f[method+'_'+x]-f[method+'_'+y]).to_numpy() for method,x,y in matches}
        a['sensitivity_batch_minus_solo']=a['batch_div_last-div_flat']-a['single_div_last-div_flat']
        a['sensitivity_mask_minus_solo']=a['mask_div_last-div_flat']-a['single_div_last-div_flat']
        g=pd.DataFrame(a)
        means=(count@g.to_numpy(dtype=np.float64))/96
        for j,key in enumerate(g):
            x=g[key].values
            family=(1 if t=='mean' else 4) if key=='single_div_last-div_flat' else (10 if t=='mean'else 40)
            lo,hi,al,ah=np.quantile(means[:,j],[.025,.975,.025/family,1-.025/family])
            stats.append(dict(tag=t,contrast=key,delta=x.mean(),sd=x.std(ddof=1),lo=lo,hi=hi,K=family,adj_lo=al,adj_hi=ah,
                win=int((x>1.e-7).sum()),loss=int((x< -1.e-7).sum()),tie=int((np.abs(x)<=1.e-7).sum()),
                min_drop_one=(x.sum()-x.max())/95,max_drop_one=(x.sum()-x.min())/95))
        scores.append(dict(tag=t,**f[cols].mean().to_dict()))
        per.append(pd.concat([tables['N'][['parent','qid','image']].assign(tag=t),g],axis=1))
    v=np.column_stack([f.single_div_last-f.single_div_flat for f in tables.values()])
    assert np.allclose(v.mean(1),avg.single_div_last-avg.single_div_flat)
    report['primary']=dict(all_four_positive=int((v.min(1)>1e-7).sum()),nonnegative_all=int((v.min(1)>=-1e-7).sum()),
                           drop_model={t:np.delete(v,i,axis=1).mean() for i,t in enumerate(models)})
    report['ancillary']={}
    for k,keep in [('exclude_old_wording',tables['N'].seen_string==0),
                   ('all_wording_unique',(tables['N'].seen_string+tables['N'].repeated_string)==0),
                   ('all_terminated',sum(f.trunc_single_div_flat for f in tables.values())==0)]:
        z=v.mean(1)[keep.values]
        y=np.random.default_rng(report['seed']).choice(z,(50000,len(z))).mean(1)
        report['ancillary'][k]=dict(n=len(z),delta=z.mean(),CI=np.quantile(y,[.025,.975]).tolist())
    interaction=[]
    for metric in ['batch_div_last-div_prev','batch_div_last-div_equal','batch_div_last-div_cal','batch_div_cal-div_writer','single_div_last-div_flat']:
        x=np.column_stack([t[metric] for t in per[:4]])
        gap=x[:,2:].mean(1)-x[:,:2].mean(1)
        y=(count@gap)/96
        lo,hi,adj_lo,adj_hi=np.quantile(y,[.025,.975,.005,.995])
        interaction.append(dict(contrast=metric,NM=x[:,:2].mean(),BE=x[:,2:].mean(),delta=gap.mean(),lo=lo,hi=hi,
                                adj_lo=adj_lo,adj_hi=adj_hi))
    pd.DataFrame(interaction).to_csv(OUT/'interactions.csv',index=False,float_format='%.11g')
    for name,table in [('paired',d),('contrasts',pd.concat(per)),('intervals',pd.DataFrame(stats)),('averages',pd.DataFrame(scores)),('costs',pd.DataFrame(plans))]:
        table.to_csv(OUT/(name+'.csv'),index=False,float_format='%.11g')
    (OUT/'evidence.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(pd.DataFrame(stats).query('contrast=="single_div_last-div_flat"').round(4).to_string(index=False))
if __name__=='__main__':
    meta,answers=dataset()
    print('96 new parents and prior 384 checked, original raw references bound',flush=True)
    for tag in 'NMBE':validate(tag)
    bootstrap(pd.DataFrame(raw_rows))



