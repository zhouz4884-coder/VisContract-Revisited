"""Complete native grids, certify tie resolution and bind every execution artifact, without reading scores."""
from guard12 import *
from design12 import grid,taglist,rows,DEVICE,ORDER
from queue12 import events
from itertools import product
from collections import Counter
import math,struct,numpy as np
def sel(vals):
 grid0=list(product([.25,.5,.8,1.,1.125,1.25,1.5,1.75,2.],repeat=2))
 def pick(use):
    mn=min(vals[k]for k in use)
    return min([k for k in use if vals[k]-mn<=max(1,abs(mn))*1.e-10],key=lambda i:(math.dist(grid0[i],(1,1))**2,grid0[i]))
 return [pick([i for i,z in enumerate(grid0)if m==2 or z[m]==1.])for m in (2,1,0)]
def validate(cell,folder):
    d=D/'cal'/folder/cell;meta=rd(d/'cal.json')
    assert meta['cell']==cell
    old=rd(A/'cal11.json')[cell[0]]
    logs=[];upstream=[];all_rows=[]
    for j in range(12):
        path=d/f'i{j:02d}.json';fileok(path,meta['pages'][j])
        r=rd(path)
        assert all(r[n]==old[j][n]for n in ['T','N','s','history','src'])and r['j']==j
        assert r['cal_check']['maxerror']==0
        if cell.endswith('kivi'):
            assert r['archive']['24']['bytes']==r['archive']['42']['bytes']
            z=r['metadata']['upstream'];assert all(q['cross']and q['dmax']==0 for q in z)
            assert set((q['side'],q['bits'])for q in z)==set(product([0,1],[2,4]))
            upstream+=z
        else:assert r['archive']['12']['bytes']==r['archive']['21']['bytes']
        for s,n in grid(cell):
            tab=r['grids'][s+'_'+n];assert tab['sha']==r['archive'][n]['sha']
            values=np.asarray(tab['raw'],float);assert values.shape==(81,r['T'])and np.max(np.abs(values.mean(1)-tab['loss']))<1.e-10
            assert all(k[2]==(0 if k[1]==1 else len(tab['active']))for k in tab['checks'])
            assert tab['vocab']>10000
            logs.append(dict(j=j,layout=n,scope=s,sha=tab['sha'],T=r['T'],vocab=tab['vocab'],repeat=tab['default_logits'],elapsed=tab['forward_s'],decode=tab['decode_s'],alias=tab.get('alias')))
        all_rows.append(r)
    for s,n in grid(cell):
        name=s+'_'+n;z=meta['tables'][name]
        a=np.array([v['grids'][name]['loss']for v in all_rows])
        assert sel(a.mean(0))==[z[k]['i']for k in ['best','soloK','soloV']]
        for j,v in enumerate(z['loo']):
            assert sel(np.mean([a[i]for i in range(12)if i!=j],axis=0))[0]==v['i'] and v['held']==a[j,v['i']]
        assert max(z['loo'],key=lambda x:(x['distance'],-x['j']))==z['stress']
    for scope,entry in meta['assets'].items():
        payload=fileok(d/(scope+'.f32'),entry['sha']).read_bytes()
        names=['24','42']if cell.endswith('kivi')else['12','21']
        assert list(struct.unpack('<4f',payload))==[np.float32(f).item()for n in names for f in meta['tables'][scope+'_'+n]['best']['g']]
    return dict(file=str((d/'cal.json').relative_to(D)),sha=hfile(d/'cal.json'),upstream=upstream,logs=logs)
def lock():
    ev=events();names=rd(D/'calendar.json')
    for job in names.values():
        row=[r for r in ev if r['job']==job]
        assert len(row)==2 and row[1]['rc']==0 and row[0]['utc']>rd(D/'protocol.lock.json')['time']
    cals={c:validate(c,names[c[0]])for c in taglist()}
    count=sum(len(v['logs'])*81 for v in cals.values())
    aliases=sum(sum(81 for x in v['logs']if x['alias'])for v in cals.values())
    assert count==42768
    a=save(D/'calibration.lock.json',dict(time=utc(),cells=cals,n=count,aliases=aliases,protocol=hfile(D/'protocol.lock.json'),grid_single_only=True))
    files=rd(D/'bind_list.json')
    for f,v in files.items():fileok(D/f,v)
    e=save(D/'execution.lock.json',dict(time=utc(),run='F01',protocol=hfile(D/'protocol.lock.json'),calibration=a,sources=files,
             manifest=hfile(D/'jobs.expected.jsonl'),seed=6123012,revision=0,scope='P0+cross, P1 only after trigger',order=ORDER,placement=DEVICE))
    print('locked',a,e,count,aliases)
def execution():
    e=rd(D/'execution.lock.json');proto=rd(D/'protocol.lock.json')
    for f,h in {**proto['sha'],**e['sources']}.items():fileok(D/f,h)
    ca=rd(fileok(D/'calibration.lock.json',e['calibration']))
    assert ca['protocol']==e['protocol']==hfile(D/'protocol.lock.json')
    assert proto['time']<ca['time']<e['time']
    return {k:rd(fileok(D/v['file'],v['sha']))for k,v in ca['cells'].items()}
if __name__=='__main__':lock()
