"""R11 pure calibration layouts and predictions. No task outcomes, dataset discovery, or CUDA."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib, itertools, json, math, re
import numpy as np

P=Path(__file__).resolve().parent
HISTORY=P/'layout11_history.json'
TAGS=('B','E','N','M','Q')
UNITS=tuple(t+'_rot' for t in TAGS)+('B_rtn','M_rtn','Q_rtn')
RISK={'B_rot':'RiskB','E_rot':'RiskE','N_rot':'RiskN','M_rot':'RiskM','Q_rot':'RiskQ','B_rtn':'RiskRTB2','M_rtn':'RiskRTM'}
ALLOW_SHA='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
BASE_SHA='a8a8a4182ed1afdfb79cd0bdd4566f87ec81835bb1f6c1bbabfa30686b065649'
OLD_SHA='680273ab88adbf01357e35cbb6a84ff88edf40c09dba6051e486a4186c1fe981'
LOCK_SHA='3bbc4b3c0db586b0a9842e838d00939120822db3d2a0e8c3a482048631a9a748'
ACT=tuple(itertools.product(range(1,6),repeat=2))
EPS=1e-10

def need(test,msg):
    if not test:raise ValueError(msg)

def digest(data):return hashlib.sha256(data).hexdigest()
def encoded(data):return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()
def canonical(layout):return digest(encoded(layout))
h=canonical

def regular(p):
    p=Path(p).absolute()
    need(p.resolve(strict=True)==p and p.is_file() and not p.is_symlink(),('not a regular local file',str(p)))
    return p

def _ints(seq):
    ans=list(seq)
    need(all(isinstance(v,(int,np.integer)) and not isinstance(v,(bool,np.bool_))for v in ans),'integer list required')
    return [int(v)for v in ans]

def cost(width,layout):
    w=_ints(width)
    need(len(layout)==len(w) and min(w)>0,'physical width')
    need(all(len(a)==2 and all(1<=n<=5 for n in _ints(a))for a in layout),'bit pair')
    return int(sum(p*(int(a)+int(b))for p,(a,b)in zip(w,layout)))

def _cf(cf,n):
    z=np.asarray(cf,np.float64)
    need(z.shape==(12,n,25)and np.isfinite(z).all(),'12 pages x physical sources x 25 finite actions')
    need(np.min(z)>=-1e-9,'negative calibration KL')
    return z

def history():
    """Read the sanitized, score-free calibration history under the current run, never rebuilding it by discovery."""
    return json.loads(regular(HISTORY).read_bytes())

def extract_history():
    """Workstation-only. All R10 paths are literal allowlisted calibration files or deployment locks."""
    r=P.parent.parent/'R10';need(r.resolve(strict=True)==r,'R10 root')
    proofs={}
    def get(name,expected):
        p=regular(r/name)
        need(p.is_relative_to(r) and '..'not in Path(name).parts,name)
        a=p.read_bytes();b=digest(a)
        need(b==expected,('receipt mismatch',name,b))
        proofs[name]=b
        return json.loads(a)
    W=get('allow10.json',ALLOW_SHA)
    need(get('protocol.lock.json',BASE_SHA)['sources']['allow10.json']==ALLOW_SHA,'bad R10 binding')
    roster=get('predictions.lock.json',LOCK_SHA)['deploy']
    seen=get('dp10_seen.json',OLD_SHA)['seen']
    need(len(W['cal'])==len(set(x['src']for x in W['cal']))==12,'CAL identities')
    out={}
    for unit,risk in RISK.items():
        tag,codec=unit.split('_')
        path='results/'+risk+'/'
        q=regular(r/(path+'predictions.lock.json'))
        root=get(path+'predictions.lock.json',digest(q.read_bytes()))
        need(root['protocol']==BASE_SHA and set(root['curves'])==set(map(str,range(12))),('wrong curves',unit))
        locks={};known=defaultdict(set)
        for rate in (('1.25','1.5')if codec=='rot'else('1.5','2.0')):
            folder=path+rate
            hits=[e for e in roster if e['folder']==folder]
            need(len(hits)==1 and hits[0]['digest']==root['local'][rate],folder)
            h=hits[0]
            a=get(folder+'/pool.lock.json',h['pool_sha'])
            m=a['meta'];locks[rate]=a
            need((m['tag'],m['codec'],m['rate'])==(tag,codec,float(rate)),folder)
            need(a['protocol']==BASE_SHA and a['local_sha']==h['digest'] and len(a['cal_ids'])==12,folder)
            need(len(a['deploy'])==h['n_deploy'],folder)
            for o in a['deploy_all']:
                need(o['sha']==canonical(o['layout'])and o['layout']==a['layouts'][o['name']],folder)
                need(cost(m['width'],o['layout'])==m['cap'],folder)
                known[o['sha']].add(rate+'/'+o['name']+'/'+o['rule'])
        raw='LS'if codec=='rot'else'RTN'
        x=locks['1.5']['meta'];w=x['width'];n=len(w);G=x['glob'];owner=x['owner']
        if tag!='Q':
            rule=W['spec'][tag]['rule'];pay=rule['price']
            need(all(v%min(pay)==0 for v in pay)and w==[v//min(pay)for v in pay],unit)
            need(rule['sources']['global']==G and rule['owner']==owner,unit)
            joint=np.asarray(W['spec'][tag]['joint'],np.float64)
            C=(joint[:,0]/.5).tolist()
            need(x['joint']==joint.tolist()and np.allclose(np.array(C)[:,None]*[4.**-a+4.**-b for a,b in ACT],joint,rtol=1e-12,atol=1e-16),('C_s',unit))
        else:
            need(G==owner==list(range(28))and w==[1]*28,unit)
            pay=[2048]*28;C=None
        curves=[];ids=[];digests={}
        for j in range(12):
            rel=path+f'i{j:04d}.json'
            a=get(rel,root['curves'][str(j)]);digests[rel]=proofs[rel]
            need(a['j']==j and 1<=a['T']<=4 and a['src']==W['cal'][j]['src'],rel)
            if tag!='Q':
                old=W['spec'][tag]['cal'][j];need(a['T']==old['T'] and a['src']==old['src'],rel)
            ident=dict(src=a['src'],T=a['T'],x=a['history'])
            need(all(l['cal_ids'][j]==ident for l in locks.values()),('order/history',rel))
            ids.append(dict(**ident,N=a['N'],s=a['s']))
            z=a['risk']['CF']
            cv=z['curves'][raw];idx=np.asarray(z['ids'][raw])
            toks=np.asarray(z['tokens'],np.float64)
            need(toks.shape[1]==a['T'] and idx.shape==(n,25)and np.min(idx)>=0 and np.max(idx)<len(toks),rel)
            need(np.allclose(toks[idx].mean(axis=-1),cv,atol=1e-14,rtol=1e-14),('CF measured values',rel))
            curves.append(cv)
        _cf(curves,n)
        oldlayouts={'CF':locks['1.5']['layouts']['CF_'+raw]}
        if codec=='rot':
            if tag!='Q':
                oldlayouts.update(J=locks['1.5']['layouts']['J'],J125=locks['1.25']['layouts']['J'],F125=locks['1.25']['layouts']['F'])
            else:
                oldlayouts.update(CF_IP=locks['1.5']['layouts']['CF_IP'],Q125_LS=locks['1.25']['layouts']['CF_LS'],Q125_IP=locks['1.25']['layouts']['CF_IP'],Q125_swap=locks['1.25']['layouts']['Q_swap'])
        seen9=sorted(seen[tag]['layouts'])if codec=='rot'else[]
        out[unit]=dict(tag=tag,codec=codec,width=w,glob=G,owner=owner,price=pay,joint=C,curves=curves,cf_files=digests,cal_ids=ids,raw=raw,archive=risk,seen={'R10':{k:sorted(v)for k,v in sorted(known.items())},'R9':seen9},old=oldlayouts)
    q=out['Q_rot']
    out['Q_rtn']=dict(tag='Q',codec='rtn',width=q['width'],glob=q['glob'],owner=q['owner'],price=q['price'],joint=None,curves=None,cf_files={},cal_ids=q['cal_ids'],raw='RTN',archive=None,seen={'R10':{},'R9':[]},old={})
    return dict(version=1,cal_n=12,units=out,receipts=proofs,allow_sha=ALLOW_SHA,protocol_sha=BASE_SHA)


def groups(tag,glob):
    z=sorted(_ints(glob))
    need(z and len(set(z))==len(z)and z[0]>=0,'invalid global sources')
    if tag=='Q':
        need(z==list(range(28)),'Qwen must have 28 independent global sources')
        return [z[i:i+4]for i in range(0,28,4)]
    need(tag in 'BENM' and len(tag)==1,'unknown tag')
    return [[s] for s in z]

def solve(width,glob,loss,cap):
    """Independent exact signed-cost solver, restricted K=2 on designated sources.
    The stored cost rank is always (float64 score, complete prefix of ordered K,V pairs).
    """
    w=_ints(width);G=set(_ints(glob));n=len(w)
    need(n and min(w)>0 and G.issubset(range(n)),'bad weights or global map')
    target=_ints([cap])[0]
    z=np.asarray(loss,np.float64)
    need(z.shape in ((n,5,5),(n,25)) and np.isfinite(z).all(),'loss shape or NaN')
    z=z.reshape((n,25)).tolist()
    mincost=sum((3 if i in G else 2)*p for i,p in enumerate(w))
    maxcost=sum((7 if i in G else 10)*p for i,p in enumerate(w))
    if target<mincost or target>maxcost:raise ValueError('infeasible exact price')
    tab={0:[(0.,())]};size=[]
    for i,weight in enumerate(w):
        options=[(weight*(k+v),float(z[i][a]),(k,v)) for a,(k,v)in enumerate(ACT) if i not in G or k==2]
        mincost-=min(c for c,_,_ in options)
        maxcost-=max(c for c,_,_ in options)
        nxt=defaultdict(list)
        for b,best in tab.items():
            for cost0,obj,u in options:
                paid=b+cost0
                if paid+mincost<=target<=paid+maxcost:
                    nxt[paid].extend((risk+obj,prefix+(u,))for risk,prefix in best)
        tab={paid:sorted(items)[:2]for paid,items in nxt.items()}
        size.append([len(tab),min(tab)if tab else None,max(tab)if tab else None])
    if target not in tab:raise ValueError('infeasible exact price')
    rows=tab[target];val,tup=rows[0];answer=[list(t)for t in tup]
    need(cost(w,answer)==target,'recheck charge')
    selected=[z[i][ACT.index(pair)]for i,pair in enumerate(tup)]
    proof=0.
    for t in selected:proof+=t
    need(proof==val and math.isfinite(proof),'non-finite objective')
    return dict(layout=answer,cap=target,score=val,source_terms=selected,per_source_paid=[s*sum(v)for s,v in zip(w,answer)],
        sha=canonical(answer),frontier_size_low_high=size,global_K2=sorted(G),curve_sha=canonical(z),
        gap=rows[1][0]-val if len(rows)>1 else None,runner=[list(t)for t in rows[1][1]]if len(rows)>1 else None)

def objective_layout(width,glob,loss,cap):
    return solve(width,glob,loss,cap)['layout']

def _features(w,G,owner,layout):
    gh=[s for s in G if layout[s][0]==1]
    return dict(cap=cost(w,layout),net=cost(w,layout)/(2*sum(w)),
        K=[sum(a==i for a,b in layout)for i in range(1,6)],
        V=[sum(b==i for a,b in layout)for i in range(1,6)],
        Kw=[sum(p for (a,b),p in zip(layout,w)if a==i)for i in range(1,6)],
        Vw=[sum(p for (a,b),p in zip(layout,w)if b==i)for i in range(1,6)],
        global_K1=gh,global_K1_count=len(gh),global_K1_weight=sum(w[s]for s in gh),
        S=sum(4.**-layout[s][0]for s in G),Sw=sum(w[s]*4.**-layout[s][0]for s in G),
        affected_readers=[i for i,s in enumerate(owner)if s in gh],
        non_global_K=[layout[i][0]for i in range(len(w))if i not in G])

def _constant(meta,names,fields):
    need(all(len({canonical(meta[name][field])for name in names})==1 for field in fields),('panel violation',names,fields))

def _shifts(layout,width,glob):
    buckets=defaultdict(list)
    for i in sorted(glob):buckets[width[i]].append(i)
    period=math.lcm(*(len(t)for t in buckets.values()))
    seen={canonical(layout):'J'};moves={};audit=[]
    for n in range(1,period):
        z=[list(t)for t in layout]
        for ids in buckets.values():
            for j,s in enumerate(ids):z[ids[(j+n)%len(ids)]]=layout[s][:]
        h=canonical(z)
        name='Jrot'+str(n)
        audit.append(dict(step=n,id=h,duplicate_of=seen.get(h)))
        if h not in seen:moves[name]=z;seen[h]=name
    return moves,dict(direction='source advances by step in ascending position within each width',strata=list(buckets.values()),period=period,moves=audit)

def _sensitivity(curves,w,G,z,cap):
    tests=[]
    for j in range(12):
        m=np.delete(curves,j,axis=0).mean(0,dtype=np.float64)
        s=solve(w,G,m,cap)
        diff=[k for k,(u,v)in enumerate(zip(z,s['layout']))if u!=v]
        original=0.
        for k,u in enumerate(z):original+=float(m[k,ACT.index(tuple(u))])
        tests.append(dict(drop=j,changed=diff,n=len(diff),layout=s['layout'],sha=s['sha'],score=s['score'],gap=s['gap'],old_minus_new=original-s['score']))
    return dict(n_changed=sum(q['n']>0 for q in tests),unique=len({q['sha']for q in tests}),tests=tests)

def make(tag,codec,curves=None,history=None):
    """Materialize all action names and aliases; no page scores used."""
    unit=tag+'_'+codec;need(unit in UNITS,('unsupported unit',unit))
    roots=history if history is not None else globals()['history']()
    inp=roots['units'][unit]
    need(inp['tag']==tag and inp['codec']==codec,'history identity')
    w=_ints(inp['width']);G=sorted(_ints(inp['glob']));owner=_ints(inp['owner']);S=len(w)
    need(set(owner)==set(range(S))and all(owner[i]==i for i in range(S)),'invalid owner map')
    gs=groups(tag,G);ds=[sum(w[i]for i in g)for g in gs]
    need(len(set(ds))==1 and len(set((len(g),tuple(w[s]for s in g))for g in gs))==1,'unequal groups')
    d=ds[0];W=sum(w)
    need((W,d)=={'B':(18,2),'E':(28,2),'N':(20,1),'M':(20,1),'Q':(28,4)}[tag],('price mismatch',unit,W,d))
    if curves is None:curves=inp['curves']
    z=_cf(curves,S)
    if inp['curves']is not None:need(np.array_equal(z,np.asarray(inp['curves'],np.float64)),'historical CF does not match')
    mean=z.mean(0,dtype=np.float64)
    base=solve(w,[],mean,3*W);high=solve(w,G,mean,3*W+d)
    old=inp['old']
    if 'CF'in old:need(base['layout']==old['CF'],('historical CF solver mismatch',unit))
    layouts={str(k)+str(v):[[k,v]for _ in w]for k in (1,2)for v in (1,2)}
    layouts.update(old);layouts['CF']=base['layout']
    audit={}
    if 'J'in layouts:
        shifts,audit=_shifts(layouts['J'],w,G);layouts.update(shifts)
    panels={}
    for p,hplus in [('A150',high['layout']),('A22',layouts['22'])]:
        hi=p+'_H';layouts[hi]=hplus
        q={'H':hi,'K':[],'V':[],'group_price':d,'high_cap':cost(w,hplus),'low_cap':cost(w,hplus)-d,'low_bpe':(cost(w,hplus)-d)/(2*W)}
        for j,g in enumerate(gs):
            for side in ('KV'if p=='A22'else 'K'):
                v=[r[:]for r in hplus];s='KV'.index(side)
                for i in g:
                    need(v[i][s]==2,'bad high reference')
                    v[i][s]=1
                name=p+'_'+side+str(j)
                need(cost(w,v)==q['low_cap'],'low price mismatch')
                layouts[name]=v;q[side].append(name)
        need(len({canonical(layouts[t])for t in q['K']+q['V']})==len(q['K']+q['V']),'duplicate low action')
        panels[p]=q
    cert={};aliases={};reads={}
    for name,v in layouts.items():
        h=canonical(v)
        cert[name]=dict(**_features(w,G,owner,v),sha=h,alias=aliases.setdefault(h,name),R10=inp['seen']['R10'].get(h,[]),R9=h in inp['seen']['R9'])
        rot=(codec=='rot')
        if name.startswith('Jrot'):modes=['0','IP']
        elif name.startswith('A'):
            modes=['0','C']
            if '_K'in name:
                modes+=['AVG1','-C','ORACLE']
                if rot:modes+=['CONST1','IP1']
        elif name in ('12','21'):
            modes=['0','ZERO','C','AVG1','-C','ORACLE']
            if rot:modes+=['IP','CONST12']
        elif name in ('11','22'):
            modes=['0','ZERO','C']+(['IP']if rot else [])
        else:modes=['0','C']+(['IP','CONST12']if rot else [])
        reads[name]=modes
    common=['cap','K','V','Kw','Vw','global_K1_count','global_K1_weight','S','Sw','non_global_K']
    for p,q in panels.items():
        _constant(cert,q['K'],common)
        need(all(layouts[k][i][1]==layouts[q['H']][i][1] for i in range(S)for k in q['K']),'V changed')
        need(all(cert[n]['global_K1']==gs[j]for j,n in enumerate(q['K'])),'K1 mismatch')
        if p=='A22':
            _constant(cert,q['V'],common)
            _constant(cert,q['K']+q['V'],['cap'])
            need(all(not cert[n]['global_K1']for n in q['V']),'invalid control')
    if 'J'in layouts:_constant(cert,[k for k in layouts if k=='J'or k.startswith('Jrot')],common)
    need(cert['12']['cap']==cert['21']['cap']==3*W,'uniform actions')
    need(all(not cert[q['H']]['global_K1']for q in panels.values()),'nonneutral high reference')
    sensitivity={k:_sensitivity(z,w,s,sol['layout'],sol['cap'])for k,s,sol in [('CF',[],base),('A150_H',G,high)]}
    return dict(unit=unit,tag=tag,codec=codec,groups=gs,width=w,price=inp['price'],glob=G,owner=owner,W=W,d=d,
        readers=[[r for r,i in enumerate(owner)if i in g]for g in gs],prior=inp['joint'],uniform=['12','21'],
        panels=panels,layouts=layouts,cert=cert,reads=reads,cycles=audit,cal_cf_sha=canonical(z.tolist()),
        cf_files=inp['cf_files'],mean_CF=mean.tolist(),sensitivity=sensitivity,solver={'CF':base,'A150_H':high})


def _series(v,n='series'):
    x=np.asarray(v,np.float64)
    need(x.shape==(12,)and np.isfinite(x).all(),(n,'expected 12 finite page means'))
    return x

def _avg(v):return math.fsum(map(float,v))/len(v)
def _sign(x):return int(x>EPS)-int(x< -EPS)
def _order(y):
    z=list(map(float,y));need(z and all(map(math.isfinite,z)),'rank values')
    lo=min(z);hi=max(z)
    # Pairwise comparator is retained because epsilon-nearness need not be transitive.
    pairs=[[_sign(x-v)for v in z]for x in z]
    ranks=[1+row.count(-1)+.5*(row.count(0)-1)for row in pairs]
    return dict(hi=[i for i,v in enumerate(z)if hi-v<=EPS],
                lo=[i for i,v in enumerate(z)if v-lo<=EPS],sign=list(map(_sign,z)),
                rank_high_first=ranks,pairs=pairs,spread=hi-lo,flat=hi-lo<=EPS)

def _opposite(r,p):
    return [[i,j]for i,x in enumerate(r)for j,y in enumerate(r)
        if x-y>EPS and p[j]-p[i]>EPS]

def _estimate(a,b,c,norm):
    def f(z):return [_avg(x)/norm for x in z]
    r0=f(a);rc=f(b);h=_avg(c)/norm
    return dict(R=[x-y for x,y in zip(r0,rc)],P=[x-h for x in rc])

def _ranking(a,b,c,energy):
    def one(drop):
        take=[i for i in range(12)if i!=drop];denom=_avg(energy[take])+1e-12 if energy is not None else 1.
        z=_estimate(a[:,take],b[:,take],c[take],denom)
        ranks={k:_order(z[k])for k in ('R','P')}
        return z,dict(**ranks,opposite=_opposite(z['R'],z['P']),lower_P_deploy=ranks['P']['lo'])
    z,r=one(-1)
    loo=[]
    for j in range(12):
        zz,rr=one(j)
        rec=dict(drop=j,**zz,opposite=rr['opposite'])
        for k in ('R','P'):
            rec[k+'_hi']=rr[k]['hi'];rec[k+'_lo']=rr[k]['lo']
            for f in ('hi','lo','pairs'):rec[k+'_'+f+'_same']=rr[k][f]==r[k][f]
        rec['opposite_same']=r['opposite']==rr['opposite']
        loo.append(rec)
    r['leave_one']=loo;r['same_fraction']={k:sum(x[k]for x in loo)/12 for k in loo[0]if k.endswith('_same')}
    return z,r

def _pseudo(plan,name,kind):
    layout=plan['layouts'][name];cert=plan['cert'][name]
    if kind=='reader':return float(len(cert['affected_readers']))
    if kind=='prior':return math.fsum(c*(4.**-k+4.**-v)for (k,v),c in zip(layout,plan['prior']))
    if kind=='k1':return float(cert['global_K1_weight'])
    if kind=='S':return float(cert['S'])
    if kind=='Sw':return float(cert['Sw'])
    if kind=='bits':return -float(cert['net'])
    raise KeyError(kind)

def _required(plan):
    return {z for panel in plan['panels'].values() for z in [panel['H']]+list(panel['K'])}

def _tables(plan,F,energy,method='local'):
    pred={};ranking={};orig={}
    for panel,q in plan['panels'].items():
        pred[panel]={};ranking[panel]={};orig[panel]={}
        keys=['kl'] if method=='kl'else ['main','k1','bits','S','Sw','reader','mse','mass','alpha','ber','in_kl','raw','floor']
        if method=='local'and plan['prior']is not None:keys.append('prior')
        matrices={}
        for kind in keys:
            def read(n,g):
                if kind in ('S','Sw','k1','bits','reader','prior'):
                    return np.full(12,_pseudo(plan,n,kind))
                if kind in ('raw','floor','in_kl','mse'):g='0'
                key={'main':'E','raw':'E','floor':'E_star'}.get(kind,kind)
                return F[n][g][key]
            a,b=[np.stack([read(n,g)for n in q['K']])for g in ['0','C']]
            c=read(q['H'],'0')
            norm=energy if kind in ('main','raw','floor','alpha')else None
            p,r=_ranking(a,b,c,norm)
            if kind in ('k1','bits','S','Sw'):
                need(r['R']['flat']and r['P']['flat'],('histogram shortcut',plan['unit'],panel,kind))
            if kind in ('k1','bits','S','Sw','reader','prior','mse','raw','floor','in_kl'):
                need(all(x==0. for x in p['R']),('unshifted invariant',plan['unit'],panel,kind))
            pred[panel][kind]=p;ranking[panel][kind]=r
            den=1. if norm is None else _avg(energy)+1e-12
            matrices[kind]={'L0':[_avg(row)/den for row in a],'LC':[_avg(row)/den for row in b],'H0':_avg(c)/den}
        orig[panel]=matrices
    return dict(pred=pred,ranking=ranking,panel_risks=orig,opposite={k:v[method if method=='kl'else 'main']['opposite']for k,v in ranking.items()})

def _uniform(F,gains,norm,hybrid):
    y={};d={}
    for g in gains:
        x={n:_avg(F[n][g]['E'])/norm for n in ['12','21']}
        d[g]=x['12']-x['21']
        y[g]={'F':x,'D':d[g],'sign_D':_sign(d[g]),'I':d['0']-d[g],'sign_I':_sign(d['0']-d[g])}
    if hybrid is not None:
        dh={};f={}
        for k in ['00','10','01','11']:
            f[k]={}
            for n in ['12','21']:
                x=hybrid[n][k]
                if isinstance(x,dict):x=x['E']
                f[k][n]=_avg(_series(x,n+'_'+k))/norm
            dh[k]=f[k]['12']-f[k]['21']
        H=dh['01']-dh['10']
        y['hybrid']=dict(F=f,D=dh,H=H,sign_H=_sign(H),sign_D={k:_sign(v)for k,v in dh.items()},
             endpoint_delta={'00':dh['00']-d['0'],'11':dh['11']-d['IP']})
    return y

def predict(plan,risk,denom,hybrid=None,aux=None):
    """Cross-fitted local predictions. Never opens a dataset. Layout keys, no hidden row lookup."""
    energy=_series(denom,'BF energy')
    need(energy.min()>=0,'negative energy')
    den=_avg(energy)+1e-12
    rot=plan['codec']=='rot'
    need((hybrid is not None)==rot,'hybrid table required for ROT only')
    F={};core=_required(plan);names=core|{'12','21'}
    for n in sorted(names):
        item=risk[n];F[n]={}
        rules=['0','C']
        if n in ('12','21')and rot:rules+=['IP','CONST12']
        for g in rules:
            a=item.get(g)
            if g=='C'and not plan['cert'][n]['global_K1']:
                if a is None:a=item['0']
            need(a is not None,('missing read',n,g))
            if not isinstance(a,dict):a={'E':a}
            f={}
            for name in (['E','E_star','mse','mass','alpha','ber','in_kl']if n in core else ['E']):
                if name in ('E_star','mse','in_kl') and g=='C':
                    f[name]=F[n]['0'][name]
                    if name in a:
                        supplied=_series(a[name],name)
                        need(np.allclose(supplied,f[name],rtol=1e-5,atol=1e-7),('unchanged risk',n,name))
                else:f[name]=_series(a[name],name)
            if g=='C'and not plan['cert'][n]['global_K1']:
                need(np.allclose(f['E'],F[n]['0']['E'],rtol=1e-6,atol=1e-7),('nonzero control',n))
            if 'E_star'in f:
                need(np.min(f['E']-f['E_star'])>=-1e-5,('negative headroom',n,g))
            F[n][g]=f
    rows=_tables(plan,F,energy)
    rows['energy']=energy.tolist();rows['denominator']=den
    rows['uniform']=_uniform(F,['0','C']+(['IP','CONST12']if rot else []),den,hybrid)
    rows['cal_inputs']={n:{g:{k:y.tolist()for k,y in item.items()}for g,item in value.items()}for n,value in F.items()}
    cover={}
    for n in sorted(core):
        r=F[n]
        a,b,s=[_avg(x)/den for x in [r['0']['E'],r['C']['E'],r['0']['E_star']]]
        cover[n]=dict(F0=a,FC=b,Fstar=s,accessible=a-b,headroom=b-s,
           ratio_floor_to_0=s/a if a>EPS else None,ratio_floor_to_C=s/b if b>EPS else None)
    rows['coverage']=cover
    rows['missing_baseline']=[] if plan['prior']is not None else ['prior']
    rows['stability']='Deletion of one CAL row from the 12 cross-fitted risk vectors. A separate DP record recomputes the 11-page common background. This does not refit offsets on 10 pages.'
    rows['failure_conditions']=['Near-saturation can suppress mass changes.','Within-image distortion or value error may dominate.','Query drift and later readers can change task outcomes.','Exact ties, floor or ceiling in U reduce the identifying power.']
    if aux is not None:rows['aux']=aux
    return rows

def strong(plan,kl):
    """Independent CAL12 full-layout KL reference, locked after the local ranking."""
    data={}
    for n in sorted(_required(plan)):
        data[n]={}
        for g in ['0','C']:
            item=kl[n].get(g)
            if item is None and g=='C'and not plan['cert'][n]['global_K1']:item=kl[n]['0']
            if isinstance(item,dict):item=item['kl']
            v=_series(item,n+'_'+g)
            need(v.min()>=-1e-8,'negative full KL')
            if g=='C' and not plan['cert'][n]['global_K1']:need(np.allclose(v,data[n]['0']['kl'],atol=1e-8,rtol=1e-5),'inactive shift control KL')
            data[n][g]=dict(kl=v)
    rows=_tables(plan,data,None,'kl')
    rows['cal_inputs']={n:{k:f['kl'].tolist()for k,f in v.items()}for n,v in data.items()}
    return rows

