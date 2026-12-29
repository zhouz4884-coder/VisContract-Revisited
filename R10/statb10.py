"""Single local evaluation after all jobs. No calibration procedures can import this file."""
from offline10 import *
import dp10 as dp,dp10_score as b3,dp10_transfer as b2,dp10_plot as bp
import itertools
from collections import defaultdict
def amount(z,v,meta,w):
    S=len(v);H=w['heads'];N=z['N'];s=z['s'];L=len(w['owner']);cost=4*(8+L+5*S)
    pp=[]
    for src,kk in enumerate(v):
        G=w['price'][src]//(4*H);u=4*s*H*G
        for side,b in enumerate(kk):
            if b==16:u+=2*H*G*N
            elif meta['codec']=='rot':u+=2*H*(G+N)+H*G*N*b//8
            else:
                n=G if side else N;c=H*(N if side else G);pad=-n%64
                u+=4*c*((n+pad)//64)+c*(n*b+pad*5)//8
        pp.append(u)
    return cost+sum(pp),pp
def old_cf(f,d):
    tab=[]
    for rate,b in [(1.25,45),(1.5,54)]:
        a=rd(safe(f'R9/results/Fit/c{b}/meta.json'))
        menus=a['menu'];w=a['width']
        opt=rd(safe(f'R9/results/Fit/c{b}/layouts.json'))
        for name in ['CF','CC']if b==45 else ['CF']:
            x=np.array([rd(f/f'i{j:04d}.json')['risk'][name]['curves']['LS']for j in range(12)]).mean(0)
            state={0:(0.,())}
            for i,opts in enumerate(menus):
                new={}
                for c,(score,seq)in state.items():
                    for q in opts:
                        k=c+w[i]*sum(q)
                        if k>b:continue
                        v=score+x[i,dp.ACTIONS.index(tuple(q))]
                        new[k]=min(new.get(k,(1e20,())),(v,seq+(q,)))
                state=new
            v=list(state[b][1]);tab.append(dict(rate=rate,name=name,old=opt[name],same=v==opt[name],restricted=v))
    write(d/'prior_cf.json',tab)
def extract(grade,d,mapping):
    # mapping list of (label, calibration folder, deployment folder, codec, model)
    two=[];three=[];cost=[];acc=[];curves=[];terms=[];wake=[];clips=[];qf=[];extras=[]
    for label,cal,dev,codec,tag in mapping:
        f=S/cal;v=S/dev;env=rd(v/'env.json')
        assert env['codec']==codec
        w=W['spec'][tag]['rule']if tag!='Q'else dict(owner=list(range(28)),price=[2048]*28,heads=4)
        rates=[1.25,1.5]if codec=='rot'else [1.5,2.]
        if tag=='B'and codec=='rot':old_cf(f,d)
        folder_lock=rd(f/'predictions.lock.json')
        for j in range(12):
            jref=f/f'i{j:04d}.json';z=rd(jref)
            assert z['src']==W['cal'][j]['src']and folder_lock['curves'][str(j)]==digest(jref)
            for condition,r in z['schedule'].items():
                cost.append(dict(tag=tag,codec=codec,scope=condition,j=j,T=z['T'],peak=z['peak'],batch=r['batch'],fwds=r['calls'],arms=r['n'],
                      sec=sum(t['sec'] for t in r['times']),teacher_delta=r['teacher']['logits'],teacher_KL=r['teacher']['kl']))
                for g,C in z['risk'][condition]['curves'].items():
                    assert len(C)==len(w['price'])
                    for s,vals in enumerate(C):
                        assert len(vals)==25
                        for h0,(k,b)in enumerate(dp.ACTIONS):
                            ix=z['risk'][condition]['ids'][g][s][h0]
                            slots=z['risk'][condition]['tokens'][ix]
                            assert len(slots)==z['T']and abs(np.mean(slots)-vals[h0])<1e-9
                            curves.append(dict(model=tag,codec=codec,j=j,condition=condition,rule=g,s=s,k=k,v=b,loss=vals[h0]))
        for b in rates:
            locks=f/str(b);plan=dp.load(locks)
            assert digest(locks/'pool.lock.json')==env['pool'][str(b)]and plan['protocol']==digest('protocol.lock.json')
            assert folder_lock['local'][str(b)]==digest(locks/'predictions.lock.json')
            for j in range(12):
                t=rd(locks/f'full{j:02d}.json')
                for k,r in t['times'].items():
                    for h0,sha in enumerate(t['keys']):
                        assert abs(np.mean(t['items'][k][h0])-plan['kl'][k][sha][j])<1.e-9
                    cost.append(dict(tag=tag,codec=codec,rate=b,scope='pool_'+k,j=j,T=r['tokens'],peak=t['peak'],batch=r['batch'],fwds=r['calls'],arms=r['n'],
                        sec=sum(t0['sec']for t0 in r['times']),construct=r['construct_s'],teacher_delta=r['teacher']['logits'],teacher_KL=r['teacher']['kl']))
            cs=plan['meta'];assert cs['tag']==tag and cs['rate']==b and cs['codec']==codec
            X=defaultdict(list);lengths=[];up=cs['rules'][-1];down=cs['rules'][0]
            for j,m in enumerate(W['dev']):
                z=rd(v/f'i{j:04d}.json');assert z['j']==j and z['idx']==m['i']and z['qids']==m['qids']and z['src']==m['src']
                ix=dict(model=tag,codec=codec,rate=b,j=j,parent=m['parent'],group=m['group'],index=m['i'])
                y=z['groups'][str(b)];lengths.append(z['N'])
                names={k['sha']+'_'+k['rule']:(k['sha'],k['rule'])for k in plan['deploy']}
                names['BF16']=('BF16','BF16')
                assert set(names)==set(y['files'])==set(y['answers'])
                w2=set(q['widths'][2]for q in y['batches']);assert len(w2)==1
                for k,hh in names.items():
                    entry=y['files'][k];ans=y['answers'][k]
                    if k!='BF16':assert dp.h(entry['layout'])==hh[0]and entry['rule']==hh[1]
                    amt,pp=amount(z,entry['layout'],cs,w)
                    assert amt==entry['bytes']and pp==entry['by_source']
                    assert ans['hist'][0]==z['hist'][0]
                    r=score(grade,ans,m['qids'])
                    rec=dict(**r,bytes=amt)
                    X[hh].append(rec)
                    w0=dict(**ix,key=k,layout=hh[0],deployment=hh[1],sha=entry['sha'],**rec,
                        ref=ans['hist'][0],own=ans['hist'][1],q1_trunc=int(not ans['first']['eos']),q2_trunc=int(not ans['own']['eos']),
                        kl1=ans['kl'][0],kl2=ans['kl'][1],width=list(w2)[0],**first_fork(y['answers']['BF16'],ans))
                    acc.append(w0)
                    if k in y['solo']:
                        e=y['solo'][k];r0=score(grade,e,m['qids']);ff=first_fork(e,ans)
                        clips.append(dict(**ix,key=k,batch=r['U'],solo=r0['U'],shift=r['U']-r0['U'],**ff))
                wake.append(dict(**ix,N=z['N'],s=z['s'],peak=z['peak'],n=len(names),batch=env['nr'],per_image_both_rates_s=z['seconds'],**{k:y[k]for k in ['write_s','read_s','deploy_s','solo_s']}))
                if codec=='rtn':
                    for k,control in y['unshifted'].items():
                        old=score(grade,control,m['qids'])
                        zr=dict(first=control['zero'][0],own=control['zero'][1])
                        extras.append(dict(**ix,key=k,nonshift=old['U'],zero=score(grade,dict(zr,kl=[0]),m['qids'])['U'],
                                  gap1=control['gap1'],gap2=control['gap2'],**first_fork(zr,control)))
                for name in ['CF','CC','POOL']:
                    if name+'_'+up not in plan['layouts']:continue
                    a1,a2=[plan['layouts'][name+'_'+q]for q in (down,up)]
                    va,vb=[dp.h(a)+'_'+up for a in (a1,a2)]
                    l,r=[y['answers'][k]for k in (va,vb)]
                    u0,u1=[score(grade,a,m['qids']) for a in [l,r]]
                    kw=dict(du=u1['U']-u0['U'],dk=u0['kl']-u1['kl'])
                    diff=first_fork(l,r)
                    solo=va in y['solo']and vb in y['solo']
                    terms.append(dict(**ix,condition=name,layout1=dp.h(a1),layout2=dp.h(a2),changes=' '.join(f'{i}={q[0]}/{q[1]}>{w0[0]}/{w0[1]}'for i,(q,w0)in enumerate(zip(a1,a2))if q!=w0),
                                     **kw,opposite=int(kw['du']*kw['dk']< -1.e-9),**diff,
                                     solo_du=score(grade,y['solo'][vb],m['qids'])['U']-score(grade,y['solo'][va],m['qids'])['U']if solo else None))
            two.append(b2.collect(locks,X));three.append(b3.collect(locks,{k:[x['U']for x in u]for k,u in X.items()}))
            bp.plot(locks,w['price'],lengths,total_bytes={s:[int(y['bytes'])for y in u]for (s,k),u in X.items()if s!='BF16'},dest=d/('layouts_'+label+'_'+str(b)))
    for k,v in [('b_training_cost',cost),('b_quality',acc),('b_judgements',terms),('b_runtime',wake),('b_single',clips),('b_rtn_zero',extras),('b_curves',curves)]:
        if v:records(d,k,v)
    z=b2.aggregate(two,d/'transfer')
    b=b3.aggregate(three,d/'predict')
    return z,b
def standard():
    return [(t,'Risk'+t,('DeployB' if t=='B' else 'Live'+t),'rot',t)for t in 'BENMQ']+[('RT'+t,('RiskRTB2' if t=='B' else 'RiskRT'+t),'LiveRT'+t,'rtn',t)for t in 'BM']