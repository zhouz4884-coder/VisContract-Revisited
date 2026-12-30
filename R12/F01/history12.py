"""Isolated R11 numeric replay. Does not import model, calibration or label readers."""
from pathlib import Path
import sys,hashlib,csv,json,numpy as np,datetime
D=Path(__file__).resolve().parent;A=D.parents[1]/'R11/A01'
def read(f):assert f.resolve(strict=True)==f;return f.read_bytes()
def h(f):return hashlib.sha256(read(f)).hexdigest()
def main(pub):
    P=Path(pub).resolve(strict=True)/'R11/A01'
    d=json.loads(read(A/'analysis/main/effective.json'));u=d['units']
    assert d['parents']==[x['parent']for x in json.loads(read(D.parents[1]/'R10/allow10.json'))['dev']]
    r=json.loads(read(P/'lock_index.json'))
    for f in ['protocol.lock.json','protocol.r2.lock.json','predictions.local.lock.json','predictions.full.lock.json','layouts.lock.json','verdict.json','frozen11.json']:
        assert r['original_sha256'][f]==h(A/f)
    assert h(P/'analysis/main/effective.json')==h(A/'analysis/main/effective.json')
    t=read(A/'amendment_01/v2/geomv2_full/geometry_only.csv').decode('utf-8-sig')
    e={(v['cell'],v['layout'],v['rule']):float(v['E_read'])for v in csv.DictReader(t.splitlines())if v['subset']=='DEV'}
    by={};buckets={'one':[],'many':[],'Q':[]}
    for c,a in u.items():
        def U(n,g='0',kl=False):
            key=('single_metrics'if n.startswith('A22')else'metrics')if kl else('single'if n.startswith('A22')else'U')
            b=a[key]['kl']if kl else a[key]
            return np.array(b[n][g],float)
        row={};rot=c.endswith('_rot');k=len(a['groups'])
        plan=json.loads(read(A/'layouts'/c/'plan.json'))
        if rot:
            for mode in ['0','IP','CONST12']:row['uniform_'+mode]=float(np.mean(U('21',mode)-U('12',mode)))
            row['ip22']=float(np.mean(U('22','IP')-U('22')))
        for g in ('0','C','CONST1')if rot else ('0','C'):
            row['A22_'+g]=float(np.mean([U('A22_V'+str(i))-U('A22_K'+str(i),g)for i in range(k)]))
        if rot:
            for i in range(k):
                n='A22_K'+str(i);key='Q'if c.startswith('Q')else('many'if len(plan['readers'][i])>1 else'one')
                z=U(n,'0',True)-U(n,'CONST1',True)
                buckets[key].append(dict(cell=c,group=i,KL_better=float(z.mean()),two=[float(x.mean())for x in np.split(z,2)],MSE=e[c,n,'CONST1']-e[c,n,'0']))
        by[c]=row
    g={k:float(np.mean([by[t+'_rot'][k]for t in 'BENM']))for k in by['B_rot']}
    q=by['Q_rot'];qrt=by['Q_rtn'];m=by['M_rtn']
    x=[g['uniform_0'],g['uniform_IP'],q['uniform_0'],q['uniform_IP'],g['uniform_CONST12'],q['uniform_CONST12'],
        g['A22_0'],g['A22_CONST1'],g['ip22'],qrt['A22_0'],qrt['A22_C'],m['A22_0']-m['A22_C']]
    ref=[44.83,.46,35.98,8.14,-.87,10.12,6.59,-3.,4.49,10.73,1.07,-.23]
    allz=sum(buckets.values(),[]);cnt=[sum(r['KL_better']>0 for r in allz),sum(min(r['two'])>0 for r in allz)]+[sum(r['MSE']>0 for r in t)for t in buckets.values()]
    print('replayed single', x,'counts',cnt)
    assert max(abs(np.array(x)-ref))<=.02000001 and cnt==[22,15,10,0,5]
    with (D/'history12.json').open('x')as f:json.dump(dict(commit='221ecc8272f08479c0161b9fab18d46bb91f37e3',verified=h(D/'audit/public11.txt'),archive=h(A/'frozen11.json'),original=h(A/'analysis/main/effective.json'),geo=h(A/'amendment_01/v2/geomv2_full/geometry_only.csv'),times=r['timeline_utc'],observed=by,G=g,cells=buckets,regression=x,ref=ref,counts=cnt,nsample=48,new=0,at=datetime.datetime.now(datetime.timezone.utc).isoformat()),f,indent=1)
if __name__=='__main__':main(sys.argv[1])
