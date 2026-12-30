"""Independent synthetic test ledger for the first scorer and both conditional P1 branches."""
from pathlib import Path
import hashlib,sys,json,itertools,copy
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import stats12 as a
import stats12_extra as e
import stats12_gate as g
import stats12_p1 as p1

def record(key,j,amount,kl):
    row=dict(zip(a.SCHEMA,key))
    return dict(**row,run='F01',j=j,split='DEV2'if j<24 else'DEV1',
                execution_id='|'.join(key)+'#'+str(j),anonymous_parent=hashlib.sha256(str(j).encode()).hexdigest(),
                U=amount,first=amount,second=amount,both=0,soft=amount,soft1=amount,soft2=amount,
                empty1=0,empty2=0,cut1=0,cut2=0,KL=kl)
def mock():
    for k in a.expected():
        c,p,scope,i,b,l,d,m,q,h=k
        for j in range(48):
            v=1+(j%7-3)*.04
            gain=(12 if c[0]!='Q'and i==str(a.COUNT[c[0]]-1)else 6)*v
            u=55.;energy=1.
            if p in ('A','A22','X'):
                if l in ('12','24'):
                    u=30.+{'00':0.,'01':2.,'10':9.,'11':11.}[m]*v
                    if d=='CONST1':u=30+gain
                elif l in ('21','42'):u=30+(14+{'00':0.,'01':1.,'10':.5,'11':1.5}[m])*v
            elif p=='C1':
                u=30+({'LL':2,'LG':4,'GL':9,'GG':11}if l=='12'else{'LL':15,'LG':15.25,'GL':15.25,'GG':15.5})[q]*v
            elif p=='C2':
                u=30+gain*{'LL':0,'LG':.3,'GL':.8,'GG':1.,'BL':.6,'BG':.9}[q]
            elif p=='B':
                u=30+gain*{'L':0,'G':1,'P':.9,'T':1.2,'H':.75,'Hc':1.4}[d]
                energy=1+(.1*v if d=='G'else 0.)
            kl=.5-u/200
            row=record(k,j,u,kl)
            if p=='B':
                row['KL_T']=kl
                if b=='ISO'and d in ('L','G'):row['E']=energy
                if not a.representative(c,int(i)):
                    for f in a.NUMERIC:
                        if f not in ('E','KL_T','KL'):row[f]=None
            yield row

def p1mock(t,b):
    for k in p1.keys(t):
        c,p,s,i,bg,l,d,m,q,h=k
        if p=='D':
            item=lambda x:a.arm(c,'B','12',x,'-',i,'ISO')
            f={'LL':0,'LG':.15,'GL':.8,'GG':1.,'pL':.1,'pG':.2,'oL':.3,'oG':.6,'F':1.2}[q]
            u=b.read(item('L'))+f*(b.read(item('G'))-b.read(item('L')))
        else:
            item=lambda x:a.arm(c,'C2','12','CONST1','-',i,a=x,h='res')
            u=b.read(item('LL'))+m.count('1')/5*(b.read(item('GG'))-b.read(item('LL')))
        for j in range(48):yield record(k,j,float(u[j]),.5-float(u[j])/200)
def test():
    if not __debug__:raise ValueError('assertions disabled')
    rows=list(mock())
    t=dict.fromkeys(g.CORE+['external_complete','external_verified'],True)
    assert len(rows)==84480
    b=a.Bank(rows)
    r=a.run(b,t,detailed=True)
    assert not r['inputs']['failed']and r['inputs']['core_ok']
    assert r['verdict']=='GO_CONFIRM'and r['publication_potential']=='STRONG_CANDIDATE'
    assert r['A']==r['R']==r['M']=={'G':True,'Q':True} and r['B']
    assert r['triggers']=={'D':True,'S':True}
    assert r['families']['FB']['rows']['shared.ref']['active']==False
    assert r['families']['FB']['rows']['shared.ref']['lo']==0
    assert len(r['details']['levels'])==1760
    for z in ('G','Q'):
        y=r['families']['FA']['rows'][z+'.I'];g.exact(y['mean'],np.mean([9.5*(1+(j%7-3)*.04)for j in range(48)]))
        assert r['checks_population'][z]['dominance']=='alpha'
    raw=e.cap_partition(np.full(48,15.),np.full(48,16.),np.arange(48)%2,(np.arange(48)//2)%2)
    assert all(np.isclose(raw[k].mean(),.25)for k in ['normalized','never_capped','persisted','newly_capped'])
    assert abs(r['details']['contrasts']['A22factor.U.G.I']['mean']-r['families']['FA']['rows']['G.I']['mean'])<1.e-9
    for key in ('G','Q'):
        assert r['checks_population'][key]['A22']
    # All four trigger combinations, scored endpoints and additive/null subset checks.
    for s,d in itertools.product([False,True],repeat=2):
        z={**r,'triggers':{'D':d,'S':s}}
        x=list(p1mock(z['triggers'],b))
        diffs=[dict(j=j,impl=h,KL_full_add=.01,KL_add_full=.02,gap_max=.005,gap_rms=.001)
               for j,h in itertools.product(range(48),p1.S_IMPL)]if s else[]
        qq=p1.run(x,diffs,z)
        assert qq['scored_endpoints_complete']and qq['scored_endpoints_ok']
        assert qq['rows']==48*(54*d+64*s)
        if s:
            g.exact(qq['contrasts']['S.copy.U.J']['mean'],0.)
            assert len(qq['ranges'])==24
        if d:
            a0=qq['contrasts']['D.U.shared.parallel']['mean'];m0=qq['contrasts']['D.U.shared.orthogonal']['mean']
            assert a0>m0>0
        if s and d:
            assert p1.run(x,diffs,z,b)['scored_endpoints_ok']
            try:p1.run(x[:-1],diffs,z)
            except ValueError:pass
            else:raise AssertionError('partial P1 admitted')
    for bad in ([rows[0],rows[0]],[rows[0],dict(rows[0],execution_id='new')],
                  [rows[0],dict(rows[1],anonymous_parent=rows[0]['anonymous_parent'])]):
        try:a.Bank(bad)
        except ValueError:pass
        else:raise AssertionError('duplicate admitted')
    missing=a.run(rows[1:],t)
    assert missing['verdict']=='INVALID_PENDING_REPAIR'
    fake=copy.deepcopy(b);fake.data[a.arm('Q_rot','C1',m='-',a='LL',h='res')]['U'][0]+=1.
    assert a.run(fake,t)['verdict']=='INVALID_PENDING_REPAIR'
    # Report only synthetic test outcomes; never write mock P0 scores.
    print('PASS primary + supplement synthetic rows',len(rows),'and all four P1 combinations, missing, duplicate, closure')
    return r
if __name__=='__main__':test()
