"""CAL12 only: closed interval solution, independently fit held-out and full tables."""
from base10 import *
import numpy as np,torch
from r11_reference import fit_shift,bern,sig
import layout11 as L
from datetime import datetime,timezone
def utc():return datetime.now(timezone.utc).isoformat()
def unitkey(tag,codec):return tag+'_'+codec
def recover(tag):
    a=[]
    for j in range(12):
        n=Path('In'+tag)/f'i{j:02d}.json';u=rd(n)
        assert u['j']==j and u['src']==W['cal'][j]['src']
        assert u['verify']['maxerror']==0
        a.append(u)
    return a
def solve(pages,codec):
    raw=[p[codec]for p in pages]
    samples=[];means=[];groups=[]
    for j,page in enumerate(raw):
        marker=[];hs=[]
        for k,u in page.items():
            a,b=map(lambda z:np.array(u[z],np.float64),['bf','raw'])
            marker.append(float(np.mean(b-a)));hs.extend(np.array(u['h']).ravel())
            if j==0:groups.extend((k,i)for i in range(a.shape[0]))
        samples.extend(hs)
        means.append(float(np.mean(marker)))
    def fold(drop):
        indices=[i for i in range(12)if i!=drop]
        layers={};rows=[]
        for k,i in groups:
            a=np.concatenate([np.array(raw[j][k]['bf'][i])for j in indices])
            b=np.concatenate([np.array(raw[j][k]['raw'][i])for j in indices])
            w=np.concatenate([np.full(len(raw[j][k]['bf'][i]),1/len(raw[j][k]['bf'][i]))for j in indices])
            out=fit_shift(a,b,w)
            assert out['identity_err']<1.e-10 and out['kl_gain']>=-1.e-10
            val=np.float32(out['c']).item()
            applied=torch.tensor(val,dtype=torch.bfloat16).item()
            layers.setdefault(k,[]).append(val)
            rows.append(dict(layer=int(k),kv=i,n=len(a),weight=float(w.sum()),sat0=int((sig(a)<.01).sum()),sat1=int((sig(a)>.99).sum()),
                             stored=val,applied=applied,**out))
        return dict(drop=drop,rows=rows,C=layers,AVG1=float(np.float32(-np.mean([means[i]for i in indices]))))
    return dict(all=fold(-1),loo=[fold(i)for i in range(12)],avg_delta=means,
       cuts=np.quantile(np.asarray(samples),[1/3,2/3]).tolist(),dead=1.e-4,cal_header='per read layer and KV head, FP32 in increasing order',
       table_bytes=len(groups)*4)
def fits():
    h=L.history()
    res={}
    for tag in 'BENMQ':
        u=recover(tag)
        for codec in (['rot','rtn']if tag in 'BMQ'else ['rot']):
            curves=[a['cf']['costs']for a in u]if tag=='Q'and codec=='rtn'else None
            ky=unitkey(tag,codec);pl=L.make(tag,codec,curves=curves,history=h)
            info=solve(u,codec)
            folder=Path('layouts')/ky
            folder.mkdir(parents=True,exist_ok=False)
            table=np.array([v['stored']for v in info['all']['rows']],dtype='<f4')
            for name,x in [('C',table),('ZERO',table*0),('NEG',-table),('AVG1',np.array([info['all']['AVG1']],dtype='<f4'))]:
                f=folder/(name+'.f32')
                with f.open('xb')as out:out.write(x.tobytes())
                assert np.array_equal(np.fromfile(f,'<f4'),x)
            info['assets']={n:digest(folder/(n+'.f32')) for n in ['C','AVG1','ZERO','NEG']}
            write(folder/'calibration.json',info)
            write(folder/'plan.json',pl)
            res[ky]=dict(plan=digest(folder/'plan.json'),table=digest(folder/'calibration.json'),assets=info['assets'],
                      cal=[digest(Path('In'+tag)/f'i{j:02d}.json')for j in range(12)],lo=table.min(),hi=table.max(),n=len(pl['layouts']))
            print(ky,len(pl['layouts']),table.min(),table.max(),flush=True)
    assert len(res)==8
    write('layouts.lock.json',dict(created=utc(),cells=res,root=digest('protocol.lock.json'),version=digest('protocol.r2.lock.json'),script=digest(__file__),planner=digest(L.__file__)))
def config(cell):
    d=Path('layouts')/cell;a=rd('layouts.lock.json')
    assert a['root']==digest('protocol.lock.json') and a['planner']==digest(L.__file__)
    checks=a['cells'][cell]
    assert digest(d/'plan.json')==checks['plan'] and digest(d/'calibration.json')==checks['table']
    info=rd(d/'calibration.json')
    for name,h in info['assets'].items():assert digest(d/(name+'.f32'))==h
    return rd(d/'plan.json'),info
if __name__=='__main__':fits()