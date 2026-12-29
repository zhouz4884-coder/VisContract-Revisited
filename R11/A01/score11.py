"""Offline only. Requires intact receipts for all five models and both panels. No GPU and no prediction writing."""
from evidence11 import *
import gzip,io
def push(d,k,g,j,v):
    a=d.setdefault(k,{}).setdefault(g,[None]*48)
    assert a[j] is None
    a[j]=v
def margins(x,sec,y):
    a=x['sequence']
    if sec=='mech':return a[y]['margins']
    return [float(t[-1])for t in a[int(y=='own')]['top']]
def track(ref,y,sec):
    for i,h in enumerate(('first','own')):
        a=ref[h];b=y[h]
        la=a['ids']+([-1]if a['eos']else[]);lb=b['ids']+([-1]if b['eos']else[])
        if la==lb:continue
        idx=next((k for k,(l,r)in enumerate(zip(la,lb))if l!=r),min(len(la),len(lb)))
        out=dict(turn=i+1,step=idx+1)
        for tag,t,m in [('ref',la,margins(ref,'uniform',h)),('arm',lb,margins(y,sec,h))]:
            if idx<len(t):
                out[tag+'_id']=t[idx];out[tag+'_gap']=m[idx]
        return out
    return dict(turn=0,step=0)
def score(h,grade,x,qids):
    m=h.score(grade,x,qids)
    for i,k in enumerate(('first','own'),1):
        v=x[k];m['empty'+str(i)]=int(v['text'].strip()=='')
        m['cut'+str(i)]=int(not v['eos'] and len(v['ids'])==24)
    assert 0<=m['U']<=100
    return m
def init(cell):
    pl=plan(cell)
    a={k:pl[k]for k in ['groups','tag','codec','layouts','width','glob']}
    pred={lab:{**LOCAL['cells'][cell]['pred'][lab],**FULL['cells'][cell]['pred'][lab]}for lab in pl['panels']}
    return dict(**a,pred=pred,closed={},valid=False,controls=False,U={},metrics={},single={},single_metrics={},override={'A150':False,'A22':False},bytes={})
def score_all(dest,evi):
    dest=Path(dest)
    route=evi['routes']
    assert len(evi['counts'])==8 and len(route['tags'])==5 and all(v['n']==48 for v in evi['counts'].values())
    for rec in evi['cross']:
        assert rec['compared']>0 and rec['diff']==0 and rec['kl_max']<1.e-8 and rec['sha_diff']==0,rec
    for job,v in evi['jobs'].items():
        assert H(job+'/env.json')==v['env']and [H(info(job,j))for j in range(48)]==v['rows']
    assert evi['full']==H('predictions.full.lock.json')
    # The scoring code and approved reader are imported only past the complete-matrix guard.
    import mech11_stats
    sys.path.insert(0,str(HERE.parents[1]/'R10'))
    import offline10 as old
    assert old.W==W
    grade=old.answers()
    parents=[doc['parent']for doc in W['dev']]
    units={cell:init(cell)for cell in LOCAL['cells']}
    dest.mkdir(parents=True)
    results=[];forks=[];cases=[];times=[]
    for tag,r in route['tags'].items():
        rows=[]
        for j,doc in enumerate(W['dev']):
            b,t,s=pages(r,j);rows.append(inspect11.row(t))
            for cell,part in t['entries'].items():
                u=units[cell];meta=b['archive'][cell];bare=meta['files']
                solo=s['entries'][cell]
                for n,q in bare.items():
                    u['bytes'].setdefault(n,[]).append(q['0']['bytes'])
                times.append(dict(cell=cell,j=j,N=b['N'],prefix=b['s'],rope_delta=b['rope_delta'],files=meta['physical'],bytes=meta['bytes'],
                    pack_s=meta['pack_s'],task_s=part['sec'],single_s=solo['sec'],task_peak=part['peak'],solo_peak=solo['peak']))
                for sec,n,g,x in [*pairs(part),*panel_pairs(part,'batch'),*panel_pairs(solo,'single')]:
                    values=score(old,grade,x,doc['qids'])
                    k=n if n not in ('A22_BF','A150_BF')else 'BF'
                    if sec=='mech':mode='IP'if g.endswith('1')else'0'
                    else:mode=g if g in bare[k]else'0'
                    meta0=bare[k][mode]
                    z=dict(cell=cell,j=j,section=sec,layout=n,rule=g)
                    if sec in ('batch','single'):
                        mat=(part if sec=='batch'else solo)[n.split('_')[0]+'_'+sec]['answers']
                        ref=mat['BF'];other=mat.get(n+'/0')
                    else:
                        ref=part['uniform']['answers']['BF']['0']
                        other=part['uniform']['answers'][n]['0']
                    forks.append(dict(**z,ref='BF',**track(ref,x,sec)))
                    if other and g!='0':forks.append(dict(**z,ref='same_layout_0',**track(other,x,sec)))
                    results.append(dict(**z,parent=doc['parent'],bytes=meta0['bytes'],sha=meta0['sha'],alias=str(x.get('alias','')),
                       k1=x['kl'][0],k2=x['kl'][1],first_length=len(x['first']['ids']),second_length=len(x['own']['ids']),sec=x.get('sec'),**values))
                    main=u['single'if sec=='single'else'U'];extra=u['single_metrics'if sec=='single'else'metrics']
                    push(main,n,g,j,values.pop('U'))
                    for k0,v in values.items():push(extra.setdefault(k0,{}),n,g,j,v)
        res=mech11_stats.aggregate(rows,grade,W,out=dest/'endpoints'/tag)
        units[tag+'_rot']['closed']=res['status']
        print(tag,'mechanism endpoints',res['status'],flush=True)
        for arm in res['arms']:
            g=arm['name'].replace('nshift','shift');ll=arm['layout'];u=units[tag+'_rot']
            assert abs(arm['U']-u['U'][ll][g][arm['j']])<1.e-9
        del rows,res
    for cell,u in units.items():
        for key in ['U','single']:
            assert all(len(arr)==48 and all(t is not None for t in arr)for m in u[key].values()for arr in m.values())
        # Archive, control and numerical flags reflect the pre-scoring audit. Endpoint closure is separate.
        assert evi['counts'][cell].get('zero_history_difference',0)==0,cell
        u['valid']=True;u['controls']=True
    csvout(dest/'answers.csv',results);csvout(dest/'time.csv',times);csvout(dest/'first_fork.csv',forks)
    obj=dict(parents=parents,units=units,scoring=dict(sha=old.digest(old.__file__),qid_count=96,allow=old.digest(old.P/'allow10.json'),opened_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    write(dest/'per_parent.json',obj)
    return obj
if __name__=='__main__':score_all(sys.argv[2],rd(sys.argv[1]))
