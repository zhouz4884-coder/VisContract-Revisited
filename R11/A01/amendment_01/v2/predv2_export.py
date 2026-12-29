"""A01 CAL12 -> v2 §4.5 four-vector allowlist. No labels, no inference, no fitted-D target."""
import json, hashlib, math, datetime, time
from pathlib import Path
import numpy as np

V=Path(__file__).resolve().parent
A=V.parents[1]
CELLS=('B_rot','B_rtn','E_rot','N_rot','M_rot','M_rtn','Q_rot','Q_rtn')
FIELDS=('e0','ec','energy')
def check(ok, why):
    if not ok: raise ValueError(why)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def get(p,h=None):
    if h is not None: check(sha(p)==h,'sha256: '+str(p.name))
    return json.loads(p.read_bytes())

def write(p,data):
    out=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(',',':'))+'\n'
    with p.open('x',encoding='utf8',newline='\n') as f: f.write(out)

def ids(plan): return ['+'.join(map(str,group)) for group in plan['groups']]

def linked():
    a=A/'layouts.lock.json'
    b=A/'predictions.local.lock.json'
    c=A/'predictions.full.lock.json'
    r=get(V/'received.json')
    x,y,z=[get(p,r['locks'][p.name]) for p in (a,b,c)]
    check(set(x['cells'])==set(y['cells'])==set(z['cells'])==set(CELLS),'eight cells')
    check(y['layouts']==z['layouts']==sha(a) and z['local']==sha(b),'layout and local links')
    return x,y,z

def d0only(z,plan):
    p=plan['panels']['A150']
    raw=z['cal_inputs']
    # The persisted file also has corrected scores. Only uncorrected channels are read here.
    def mean(n):
        v=raw[n]['0']
        check(len(v)==12 and all(map(math.isfinite,v)),'D0 CAL12')
        return math.fsum(v)/12
    low=list(map(mean,p['K']))
    high=mean(p['H'])
    t=z['panel_risks']['A150']['kl']
    check(t['L0']==low and t['H0']==high,'whole-background D0')
    return [v-high for v in low]

def atom_page(cell,plan,table,g,i,filepath):
    check(g['detail']==filepath.name and sha(filepath)==g['sha'],'CAL geometry hash')
    with np.load(filepath,allow_pickle=False) as f:
        a=f['a']
    keys=g['keys']
    n,h,t=g['kv_heads'],g['heads'],g['T']
    check(t>0 and h>0 and n>0 and h%n==0 and len(set(keys))==len(keys),'axes')
    check(a.shape==(len(g['sources']),h,t,len(keys)) and a.dtype==np.float64,'atom shape/dtype')
    checked=table['loo'][i]
    check(checked['drop']==i,'crossfit index')
    rd={(r['layer'],r['kv']):r for r in checked['rows']}
    readers=sorted(r for lst in plan['readers'] for r in lst)
    check(len(readers)==len(set(readers)) and len(rd)==len(readers)*n==len(checked['rows']),'reader axes')
    def val(i,k): return a[i,...,keys.index(k)]
    def same(x,y): check(np.array_equal(x,y),'E or support mismatch')
    result={k:[] for k in FIELDS}
    cover=[]
    for panel,p in plan['panels'].items():
        for name in [p['H']]+p['K']:
            ix=g['idx'][name]
            for mode in ['0','C']:
                take=ix[mode]
                check(len(take)==len(readers),'reader count')
                for atom,r in zip(take,readers):
                    owner=plan['owner'][r]
                    k,v=plan['layouts'][name][owner]
                    rule='C' if k==1 and mode=='C' else '0'
                    check(g['sources'][atom]==[r,owner,k,v,'LS',rule], 'atom owner and action')
                    for key,field in [('stored','shift_requested'),('applied','shift_applied')]:
                        vec=[rd[(r,j)][key] if rule=='C' else 0. for j in range(n)]
                        shift=np.repeat(vec,h//n)
                        same(val(atom,field),np.broadcast_to(shift[:,None],(h,t)))
                check(np.isclose(np.mean(val(take,'E_read')),g['risk'][name][mode]['E'],
                                 rtol=1e-12,atol=1e-12),'locked F page replay')
                check(np.isclose(np.mean(val(take,'bf_energy')),g['denom'],
                                 rtol=1e-12,atol=1e-12),'locked F energy')
            if panel!='A150' or name==p['H']: continue
            s=p['K'].index(name)
            subset=[j for j,r in enumerate(readers) if plan['owner'][r] in plan['groups'][s]]
            check([readers[j] for j in subset]==plan['readers'][s]==plan['cert'][name]['affected_readers'],
                  'all and only readers of lowered K')
            ix0=[ix['0'][j] for j in subset]
            ixc=[ix['C'][j] for j in subset]
            check(len(subset)>0 and set(ix0).isdisjoint(ixc),'no active group')
            for key in ['E0','EC','bf_energy','alpha','ell','KL_in','delta_vis_raw','m_norm']:
                same(val(ix0,key),val(ixc,key))
            same(val(ix0,'E_read'),val(ixc,'E0'))
            same(val(ixc,'E_read'),val(ixc,'EC'))
            # Same fixed reader, head and word weights on the restricted support.
            for k,field in zip(FIELDS,['E0','EC','bf_energy']):
                value=float(np.mean(val(ixc,field),dtype=np.float64))
                check(math.isfinite(value) and value>=0,'invalid local vector')
                result[k].append(value)
            cover.append(len(subset)*h*t)
    check(all(len(v)==len(plan['groups']) for v in result.values()),'complete A150 only')
    return dict(fold=i,atom_sha256=g['sha'],n=cover,**result)

def extract(cell,all_locks):
    x,y,z=[q['cells'][cell] for q in all_locks]
    folder=A/'layouts'/cell
    plan=get(folder/'plan.json',x['plan'])
    table=get(folder/'calibration.json',x['table'])
    tag,codec=cell.split('_')
    check(plan['unit']==cell and plan['tag']==tag and plan['codec']==codec,'unit')
    p0=d0only(z,plan)
    cal=get(A/'../../R10/allow10.json',get(A/'protocol.r2.lock.json')['allow'])['cal']
    rows=[]
    for i in range(12):
        name=f'i{i:02d}.json'
        g=get(A/('Geo'+cell)/name,y['source'][name])
        check(g['src']==cal[i]['src'] and g['turn']==0 and g['j']==i and g['model']==tag and g['codec']==codec,'CAL order')
        rows.append(atom_page(cell,plan,table,g,i,A/('Geo'+cell)/f'c{i:02d}.npz'))
    avg={k:[math.fsum(c)/12 for c in zip(*(r[k] for r in rows))] for k in FIELDS}
    return dict(available=True,ids=ids(plan),p0d=p0,**avg),dict(readers=plan['readers'],pages=rows)

def main():
    started=utc()
    t=time.monotonic()
    locks=linked()
    vectors={}; detail={}
    for k in CELLS:
        try:
            vectors[k],detail[k]=extract(k,locks)
        except (FileNotFoundError,ValueError,KeyError,IndexError) as e:
            vectors[k]=dict(available=False,reason=f'{type(e).__name__}: {e.args[1] if isinstance(e,FileNotFoundError) else str(e)}')
            detail[k]=dict(error=vectors[k]['reason'])
        print(k,vectors[k].get('reason','verified'),flush=True)
    path=V/'predv2_cal.json'
    write(path,vectors)
    report=dict(started_utc=started,created_utc=utc(),seconds=time.monotonic()-t,
                inputs={n:sha(A/n) for n in ['predictions.full.lock.json','predictions.local.lock.json','layouts.lock.json']},
                script=sha(Path(__file__)),cal=sha(path),detail=detail)
    write(V/'predv2_support.json',report)
    print('CAL export',sum(v['available'] for v in vectors.values()),sha(path))

if __name__=='__main__': main()
