"""Reconstruct the frozen Qwen three-action choices from anonymous OOF values."""
from statistics import fmean
from pathlib import Path
import json,math,hashlib,sys

ARMS=('raw','half','full')
METRICS=('R','RV','RAV','KLpos')
def req(x,msg):
    if not x:raise ValueError(msg)
def check(p):
    cal=json.loads((p/'Q_cal.json').read_bytes())
    src=p.parent/'qread15.py'
    if src.is_file():req(hashlib.sha256(src.read_bytes()).hexdigest()==cal['source'],'Wrong code SHA')
    req(cal['schema']=='Q15cal-v1' and cal['model']=='Q' and cal['menu']==list(ARMS),'Unrecognized menu')
    req(len(cal['beta'])==len(cal['head']['actual'])==len(cal['scale'])==len(cal['thetaKN'])==28,'Missing layer')
    for j,layer in enumerate(cal['beta']):
        req(len(layer)==28 and all(.5<=v<=2 for v in layer),'Invalid beta')
        req(len(cal['head']['actual'][j])==28 and all(0<=v<=1 for v in cal['head']['actual'][j]),'Invalid static weight')
        req(len(cal['thetaKN'][j])==2 and all(-1<=v<=1 for v in cal['thetaKN'][j]),'Invalid KN parameters')
        req(cal['scale'][j]>0,'Training denominator invalid')
        for key in ('addr','head'):
            fit=cal['diagnostics'][j][key]
            req(fit['converged'] and fit['projected_grad_inf']<=1.e-7,'Joint fit not converged')
    rows=cal['rows']
    req(len(rows)==336 and {(r['j'],r['layer'])for r in rows}=={(j,i)for i in range(28) for j in range(12)},'Coverage')
    out={}
    for mode in ('unit','actual'):
        out[mode]={}
        for m in METRICS:
            def losses(k):
                loss=[fmean(r[mode][k][m]for r in rows if r['j']==j)for j in range(12)]
                req(all(math.isfinite(x) and x>=-1e-10 for x in loss),'Loss invalid')
                req(abs(fmean(loss)-cal['errors'][mode][m][k])<=1e-9,'Loss mismatch')
                return loss
            score={k:losses(k) for k in (*ARMS,'equal')}
            def pick(ii):
                means={k:fmean(score[k][i]for i in ii)for k in ARMS}
                return next(k for k in ARMS if means[k]<=min(means.values())+1e-9)
            main=pick(range(12))
            req(main==cal['choice'][mode][m] and cal['tie']==1.e-9,'Selection mismatch')
            drop=[pick([i for i in range(12)if i!=j])for j in range(12)]
            out[mode][m]=dict(selected=main,drop_no_refit_agreement=sum(v==main for v in drop),means={k:fmean(v)for k,v in score.items()})
    for r in rows:
        for arm in (*ARMS,'equal'):
            req(r['actual'][arm]['KLpos']==r['unit'][arm]['KLpos'],'Unit V changed position KL')
        for m in ('R','RV','RAV'):
            l=r['actual']
            D=2*(l['raw'][m]+l['full'][m]-2*l['half'][m])
            t=cal['t_equal']
            req(abs((1-t)*l['raw'][m]+t*l['full'][m]-t*(1-t)*D-l['equal'][m])<=1e-9,'Interpolated loss mismatch')
    req(abs(out['actual']['R']['means']['equal']-out['actual']['R']['means']['full'])<1.e-8,'Equal-pair drift')
    return dict(status='verified',selection=out,parents=12,sites=336)
if __name__=='__main__':
    root=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).resolve().parent/'public'
    print(json.dumps(check(root),allow_nan=False,indent=2))
