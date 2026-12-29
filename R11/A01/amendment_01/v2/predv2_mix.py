"""Exploratory §4.5. Sole data input: four whitelisted CAL arrays per unit."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import time
import numpy as np
from choice_check import EPS,hybrid_probe

HERE=Path(__file__).resolve().parent
UNITS=('B_rot','B_rtn','E_rot','N_rot','M_rot','M_rtn','Q_rot','Q_rtn')
def require(ok,why):
    if not ok: raise ValueError(why)

def sha(b):return hashlib.sha256(b).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def choose(x):
    y=np.asarray(x)
    w=(y-y.min()<=EPS).astype(float)
    return (w/w.sum()).tolist()

def compute(d):
    if not d['available']:
        require(set(d)=={'available','reason'},'non-allowlisted missing row')
        return dict(available=False,reason=d['reason'])
    require(set(d)=={'ids','available','p0d','e0','ec','energy'},'non-allowlisted variable')
    ids=d['ids']
    g=len(ids)
    require(g>=2 and len(set(ids))==g,'incomplete ids')
    vectors=[np.asarray(d[k],np.float64) for k in ('p0d','e0','ec','energy')]
    require(all(x.shape==(g,) for x in vectors),'incomplete risk vector')
    if not np.isfinite(vectors).all():
        return dict(available=False,reason='nonfinite CAL')
    p,a,c,h=vectors
    probe=hybrid_probe(p,a,c,h)
    if probe is None:
        bad=[ids[i] for i in np.flatnonzero(a<=1e-12*np.maximum(c,h))]
        return dict(available=False,reason='unsafe E0: '+str(bad) if bad else 'nonfinite ratio or product')
    y=probe['risk']
    rho=probe['ratio']
    wc=choose(y)
    return dict(available=True,ids=ids,p0=p.tolist(),pc=y.tolist(),w0=choose(p),wc=wc,
                rho=rho.tolist(),e0=a.tolist(),ec=c.tolist(),energy=h.tolist(),
                selected=[i for i,w in zip(ids,wc) if w],
                nonpositive=[i for i,w in zip(ids,p) if w<=0],
                above_one=[i for i,w in zip(ids,rho) if w>1],max_rho=float(rho.max()))

def main():
    start=now(); timer=time.perf_counter()
    inp=(HERE/'predv2_cal.json').read_bytes()
    data=json.loads(inp)
    require(set(data)==set(UNITS),'incomplete cells')
    cells={u:compute(data[u]) for u in UNITS}
    result=dict(used_for_verdict=False,phase='post-lock exploratory CAL only, prior ranks already seen',
                script=sha(Path(__file__).read_bytes()),choice=sha((HERE/'choice_check.py').read_bytes()),
                input_sha256=sha(inp),started_utc=start,created_utc=now(),
                seconds=time.perf_counter()-timer,cells=cells)
    raw=(json.dumps(result,allow_nan=False,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf8')
    path=HERE/'predv2_mix.lock.json'
    with path.open('xb') as f: f.write(raw)
    print(path.name,sha(raw),'available',sum(c['available'] for c in cells.values()),'elapsed',result['seconds'])
if __name__=='__main__':main()
