"""Immutable, completed-condition locks. No DEV files or historical quality enter."""
from fit11 import *
import os
from pathlib import Path
def handle(d,part):
    if d.is_file():raise FileExistsError(d)
    cells=rd('layouts.lock.json')['cells'];assert len(cells)==8 and set(cells)==set(part)
    return dict(layouts=digest('layouts.lock.json'),utc=utc(),protocol=digest('protocol.r2.lock.json'),
             code=digest(__file__),planner=digest('layout11.py'),jobs=part)
def ready(job):
    events=[json.loads(x)for x in Path('workers11.jsonl').read_text().splitlines()if x.strip()]
    row=next(q for q in events if q['op']=='end'and q['job']==job)
    assert row['rc']==0
def read_local(cell,job):
    ready(job);pl,cf=config(cell)
    d=Path(job);raw=[rd(d/f'i{i:02d}.json')for i in range(12)]
    asserts=[r['src']==W['cal'][i]['src']and r['j']==i and r['codec']==pl['codec']and r['model']==pl['tag'] for i,r in enumerate(raw)]
    assert all(asserts)
    risk={n:{g:{k:[r['risk'][n][g][k]for r in raw]for k in vals}for g,vals in v.items()}for n,v in raw[0]['risk'].items()}
    hybrid={n:{k:[r['mix'][n][k]for r in raw]for k in raw[0]['mix'][n]}for n in ('12','21')}if pl['codec']=='rot'else None
    denom=[r['denom']for r in raw]
    aux={}
    for name in ['12','A150_H','A22_H']+pl['panels']['A150']['K']+pl['panels']['A22']['K']:
        rg=risk[name]
        vals={k:float(np.mean(rg['0'][k]))for k in ['E','E_star','in_kl','ber']}
        e=vals['E'];c=float(np.mean(rg['C']['E']))
        vals.update(EC=c,expected='no K1 action' if not pl['cert'][name]['global_K1'] else 'small or negative CAL recovery'if e-c<=1e-10 else 'content limitation'if vals['E_star']>e*.5 else 'uniform mass correction may help',oracle_gap=c-vals['E_star'])
        aux[name]=vals
    name=pl['panels']['A150']['K']
    z=[r['0']['E_star']for k,r in risk.items()if k in name]
    f0=np.array([risk[k]['0']['E']for k in name]);fc=np.array([risk[k]['C']['E']for k in name])
    top=np.mean(z);total=f0.mean()
    avg=cf['avg_delta']
    avgbert=np.mean([[risk[k]['0']['ber'][i]-risk[k]['C']['ber'][i]for k in name]for i in range(12)])
    alpha_diff=[];sats=[]
    for j in range(12):
        u=rd(Path('In'+pl['tag'])/f'i{j:02d}.json')[pl['codec']]
        ss=[];ds=[]
        for r in u.values():
            a,b=[1/(1+np.exp(-np.asarray(r[t])))for t in ('bf','raw')]
            ss.append(np.mean((a<.01)|(a>.99)))
            ds.append(np.mean(abs(a-b)))
        alpha_diff.append(np.mean(ds));sats.append(np.mean(ss))
    ag=dict(mean_signed_delta=float(np.mean(avg)),sign_delta=int(np.sign(np.mean(avg))),delta_ber_gain=float(avgbert),sign_ber=int(np.sign(avgbert)),
       E_star_fraction=float(top/total)if total>1e-12 else None,mean_abs_probability_change=float(np.mean(alpha_diff)),saturated_fraction=float(np.mean(sats)),
       mean_REC=float((f0-fc).mean()),limitations=aux,
       anticipated_boundary='small probability response'if np.mean(alpha_diff)<.01 else 'content limitation'if top>.5*total else 'mass-sensitive; check failure if later trajectories obscure local change')
    pred=L.predict(pl,risk,denom,hybrid,aux=ag)
    pred['source']={f'i{j:02d}.json':digest(d/f'i{j:02d}.json')for j in range(12)}
    return pred
def run(which,filename,*args):
    jobs=dict(a.split('=')for a in args)
    d=Path(filename);keydata=handle(d,jobs);data={}
    if which=='local':
        for c,j in jobs.items():data[c]=read_local(c,j)
    elif which=='full':
        local=rd('predictions.local.lock.json')
        assert set(jobs)==set(local['cells'])
        keydata['local']=digest('predictions.local.lock.json')
        for c,j in jobs.items():
            ready(Path(j).parts[0])
            z=rd(Path(j)/'result.json');assert z['local']==keydata['local']and z['cell']==c
            pl,cf=config(c);v=L.strong(pl,z['kl'])
            v['result']=digest(Path(j)/'result.json');data[c]=v
    else:raise ValueError(which)
    write(d,dict(**keydata,locked=utc(),cells=data))
    print('completed',filename,digest(d))
if __name__=='__main__':run(*sys.argv[1:])