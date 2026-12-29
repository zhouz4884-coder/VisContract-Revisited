"""Local retrospective audit. No GPU calibration imports this file."""
import json,hashlib,sys,re,subprocess,collections,ast,csv
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent;R=D.parents[1]/'R10'
def H(p):
    assert p.resolve()==p
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(f):
    p=R/f;assert p.resolve()==p
    return json.loads(p.read_bytes())
def canon(v):return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()
def run():
    old=json.loads((D/'tests/r10_audit.json').read_bytes())
    assert old==json.loads((D.parent/'kit/r10_audit.json').read_bytes())
    manifest=rd('allow10.json')
    assert H(R/'allow10.json')==rd('protocol.lock.json')['sources']['allow10.json']=='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
    pid=[v['parent']for v in manifest['dev']]
    assert len(set(pid))==len(pid)==48
    assert len({r['src']for r in manifest['cal']+manifest['dev']})==60
    q=pd.read_csv(R/'measurements/final/b_quality.csv',encoding='utf-8-sig')
    assert all(pid[i]==r for i,r in q[['j','parent']].drop_duplicates().itertuples(index=False))
    rows=[];signs=[];layouts={};evidence={};reg={}
    for tag in 'BENMQ':
        for b in (1.25,1.5):
            m=rd(f'results/Risk{tag}/{b}/pool.lock.json');G=m['meta']['glob']
            pool=rd(f'results/Risk{tag}/{b}/predictions.lock.json')['plan']['pool']
            a=q[(q.model==tag)&(q.codec=='rot')&(q.rate==b)]
            deployed={x['sha']for x in m['deploy_all']};assert deployed==set(a.layout)-{'BF16'}
            layouts[f'{tag}_{b}']=dict(registered={n:canon(z)for n,z in m['layouts'].items()},deployed=sorted(deployed))
            for j,p in enumerate(m['pairs']):
                x,y=pool[p['a']],pool[p['b']]
                assert [canon(x),canon(y)]==[p['a'],p['b']]
                k1=lambda x:sum(x[s][0]==1 for s in G)
                S=lambda x:sum(4.**-x[s][0]for s in G)
                signed=lambda z:int(z>1e-10)-int(z< -1e-10)
                sign=signed(S(x)-S(y));pred=m['predictions'][p['id']]['alpha']['sign']
                if b==1.25 and tag!='Q':signs.append([sign,pred])
                u=dict(tag=tag,rate=b,pair=j,id=p['id'],anchor=p['a'],neighbor=p['b'],K1a=k1(x),K1b=k1(y),changed=k1(x)!=k1(y),
                       moves=' '.join(f'{s}:K{v[0]}V{v[1]}-K{z[0]}V{z[1]}'for s,(v,z)in enumerate(zip(x,y))if v!=z),
                       donors=[s for s,(v,z)in enumerate(zip(x,y))if sum(z)<sum(v)],sign_S=sign,sign_alpha=pred)
                for g in ('LS','IP'):
                    def y0(i):
                        vals=a[(a.deployment==g)&(a.layout==i)].sort_values('j')
                        assert vals.j.tolist()==list(range(48))
                        return vals.U.to_numpy()
                    d=y0(p['b'])-y0(p['a'])
                    u[g+'_abs']=float(np.mean(abs(d)));u[g+'_absmean']=float(abs(np.mean(d)))
                    u[g+'_d']=d.tolist()
                rows.append(u)
    acc=sum(t==p for t,p in signs)
    print('signed S matches alpha',acc,len(signs))
    for b in (1.25,1.5):
        for flag in (True,False):
            r=[x for x in rows if x['rate']==b and x['tag']!='Q' and x['changed']==flag]
            ans={k:np.mean([a[k]for a in r])for k in ['LS_abs','IP_abs','LS_absmean','IP_absmean']}
            u=dict(n=len(r),anchors=collections.Counter(x['anchor'] for x in r),**ans)
            a=np.mean([np.abs(q['LS_d'])-np.abs(q['IP_d'])for q in r],0)
            ci=np.quantile(a[np.random.default_rng(6122911).integers(len(a),size=(50000,len(a)))].mean(1),[.025,.975])
            u.update(diff=float(a.mean()),ordinary=ci.tolist())
            evidence[f'{b}_{flag}']=u;print(b,flag,len(r),ans)
    for tag in ['RTB2','RTM']:
        for b in (1.5,2.0):
            m=rd(f'results/Risk{tag}/{b}/pool.lock.json');layouts[f'{tag}_{b}']=dict(registered={n:canon(z)for n,z in m['layouts'].items()},deployed=sorted({x['sha']for x in m['deploy_all']}))
    reg['A10']=rd('measurements/final/native/stats.json')['gate']['BE']
    reg['decision']=rd('measurements/final/transfer/b2_gate.json')
    reg['historical_JF']=rd('verdict.json')['I']
    src=['README.md','report.zh.md','supplement.zh.md','theory.zh.md','endpoint_audit.zh.md','reproduce.zh.md','decision_card.zh.md','qq10_interface.md','dp10_interface.md','verified_final/jobs.csv','protocol.lock.json','allow10.json']
    info=dict(baseline=old['ref'],time_scope='R10-only. A01 predictions never import this document.',old=old,known_layouts=layouts,
         allowed_dev=manifest['dev'],calibration=manifest['cal'],seen=rows,absolute_gap=evidence,known=reg,sign_audit=dict(correct=acc,n=len(signs)),
         historical_sources={f:H(R/f)for f in src},new_samples=0,unknown=['Q1.5 K1V2 has zero deployment rows','Q signed visual logits','Q_RTN full menu and same-histogram arms','all new C tables and interventions'])
    with (D/'observed.json').open('x',encoding='utf8')as file:json.dump(info,file,indent=1,ensure_ascii=False)
if __name__=='__main__':run()