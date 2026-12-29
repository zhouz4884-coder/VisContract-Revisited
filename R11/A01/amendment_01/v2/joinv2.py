"""No label reader. Join only accepted task scores to the fixed-query CPU result after R11 verdict."""
import os,sys,json,csv,hashlib
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
D=Path(__file__).resolve().parent;P=D.parents[1]
assert __debug__ and P==Path.cwd()
def read(p):
    assert p.resolve(strict=True)==p and p.is_relative_to(P)
    return p.read_bytes()
def sha(p):return hashlib.sha256(read(p)).hexdigest()
def emit(dst,rows):
    with dst.open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def end(digit,t):
    a=np.asarray(t,float);assert a.shape==(48,) and np.isfinite(a).all()
    return {digit:a}
def main(groot):
    verdict=sha(P/'verdict.json');assert verdict==sha(P/'analysis/main/decision.json')
    inp=P/'analysis/main/effective.json'
    assert sha(inp)==json.loads(read(P/'verdict.json'))['effective_sha']
    data=json.loads(read(inp));parents=data['parents']
    assert len(parents)==len(set(parents))==48
    idx=np.random.default_rng(6122911).integers(0,48,(50000,48))
    b=(np.arange(50000)*48)[:,None]
    weights=np.bincount((idx+b).ravel(),minlength=48*50000).reshape(50000,48)/48.
    src=D/groot/'geometry_only.csv'
    gg=list(csv.DictReader(read(src).decode('utf-8-sig').splitlines()))
    score={};arrays={};PREF=['Q_rot','Q_rtn','B_rot','B_rtn','E_rot','N_rot','M_rot','M_rtn']
    def describe(key,x):
        x=np.asarray(x,float);assert x.shape==(48,) and np.isfinite(x).all()
        lo,hi=np.quantile(weights@x,[.025,.975])
        return {key:float(x.mean()),key+'_lo':lo,key+'_hi':hi,key+'_DEV2':x[:24].mean(),key+'_DEV1':x[24:].mean(),key+'_nz':int(np.sum(abs(x)>1.e-10))}
    stats=[];mt=[]
    for cell in PREF:
        v=data['units'][cell];u=v['U']
        for n in ('12','21'):
            for rule in ['0','C','AVG1','-C']+(['IP','CONST12']if cell.endswith('_rot')else[]):
                y=np.array(u[n][rule]);base=np.array(u[n]['0'])
                assert y.shape==base.shape==(48,)
                dg=np.array(u['21'][rule])-np.array(u['12'][rule]);d0=np.array(u['21']['0'])-np.array(u['12']['0'])
                if rule=='C':np.testing.assert_allclose(d0-dg,np.array(u['12']['C'])-np.array(u['12']['0']),atol=1e-10,rtol=0.)
                arr={'U':y,'dU':y-base,'D':dg,'I':d0-dg,'C_minus_AVG1':np.array(u[n]['C'])-u[n]['AVG1'],'C_minus_neg':np.array(u[n]['C'])-u[n]['-C']}
                arrays[cell,n,rule]=arr
                zz=dict(cell=cell,layout=n,rule=rule,source='single native / zero-matched offset',same_file=rule!='IP',I_C_duplicate=int(rule=='C'),verdict_sha=verdict)
                for k,z in arr.items():zz.update(describe(k,z))
                stats.append(zz);score[cell,n,rule]=zz
        for label in ['A150','A22']:
            src0='single' if v['override'][label]else'U'
            s=v[src0];w=np.stack([np.array(s[label+f'_K{i}']['C'])-s[label+f'_K{i}']['0']for i in range(len(v['groups']))])
            mt.append(dict(cell=cell,panel=label,source=src0,**describe('R_all',w.mean(0))))
    cols=['cell','model','codec','layout','rule','subset','bias_pp','mae_pp','partition_kl_nat','E_read_minus_E0','E_read_minus_E_star','E_star']
    z=[];matches=set()
    for g in gg:
        if g['layout']not in ('12','21'):continue
        a=(g['cell'],g['layout'],g['rule']);sub=g['subset']
        row={k:g.get(k,'')for k in cols}
        if sub.startswith('DEV')and a in score:
            ix={'DEV':slice(None),'DEV2':slice(0,24),'DEV1':slice(24,None)}[sub]
            for k,y in arrays[a].items():row[k]=y[ix].mean()
            if sub=='DEV':
                matches.add(a);row.update(score[a])
            row['rows']=len(y[ix]);row['task_source']='paired autonomous; fixed-query readout is diagnostic'
        elif sub.startswith('CAL'):row['missing_reason']='no CAL gold or U by design'
        else:row['missing_reason']='geometry-only auxiliary reading'
        row.update(g);z.append(row)
    for a in score:
        if a not in matches:
            z.append(dict(**score[a],subset='DEV',missing_reason='no matching geometry in export'))
    assert len(matches)>=32
    z.sort(key=lambda a:(PREF.index(a['cell']),a['layout'],a['subset'],a['rule']))
    emit(D/'geometry_to_task.csv',z);emit(D/'uniform_task.csv',stats);emit(D/'panel_recovery.csv',mt)
    q=[g for g in z if g['cell']in ['Q_rot','Q_rtn']and g['layout']=='12'and g['subset']=='DEV'and g['rule']in ('0','C')]
    print('uniform geometry',len(z),'joined',len(matches),'of',len(score))
    print([(x['cell'],x['rule'],x.get('mae_pp'),round(x['dU'],3))for x in q])
if __name__=='__main__':main(sys.argv[1])
