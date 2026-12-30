"""Compute locked P0 decision on workstation. Neither estimator consumes the other's output."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
import stats12,stats12_extra,stats12_p1,second12
from seal12 import *
def datafile(dest,receipt,f):
    return fileok(dest/f,receipt['sources'][f])
def wide(folder,kind,raw=False):
    receipt=rd(folder/'score.receipt.json')
    assert receipt['input_sha']==hfile(D/(kind+'.receipt.json'))
    if raw:
        with gzip.open(datafile(folder,receipt,'scored.jsonl.gz'),'rt',encoding='utf8')as f:
            for l in f:
                v=json.loads(l)
                if v['impl']!='raw':yield v
    else:
        with gzip.open(datafile(folder,receipt,'anonymous.csv.gz'),'rt',encoding='utf-8-sig',newline='')as f:
            for v in csv.DictReader(f):
                if v['impl']!='raw':yield v
def technology(p):
    receipt=rd(D/'P0.receipt.json')
    audit=rd(fileok(D/receipt['folder']/'audit.json',receipt['proof']))
    assert receipt['execution_lock']==hfile(D/'execution.lock.json') and receipt['n_independent']==0
    cal=rd(fileok(D/'calibration.lock.json',rd(D/'execution.lock.json')['calibration']))
    proof=rd(D/'audit/cross.pass.json')
    assert proof['execution']==receipt['execution_lock']
    logs=rd(p/'score.receipt.json');assert logs['phase']=='P0'and logs['input_sha']==hfile(D/'P0.receipt.json')
    ext=[cal['cells'][t+'_kivi']['upstream']for t in 'BQ']
    upstream=all(all(r['cross']and r['dmax']==0 for r in block)and len(block)>=48 for block in ext)
    return dict(data=bool(receipt['allow']==W_HASH and receipt['n_dev']==48 and receipt['n_cal']==12),
         isolation=bool(rd(D/'audit/preflight.json')['denied']==7 and logs['reader']['n_questions']==96),
         pricing=bool(audit['physical']and receipt['complete']),archive=bool(receipt['complete']and audit['physical']and len(audit['rows'])>=5),
         locks=bool(receipt['execution_lock']==hfile(D/'execution.lock.json')and audit['matrix_sha']==hfile(D/'jobs.expected.jsonl')),
         endpoints=bool(audit['old_n']==48*(48+25+25+58+88)and len(audit['old_mismatch'])==0),
         numeric=bool(audit['max_fp32']<=1. and audit['old_max']<1.e-8 and rd(D/'results/geometry/geo12_receipt.json')['complete']),
         replication=bool(proof['passed']and proof['total']==3620 and proof['max_kl']<1.e-8),
         coverage=bool(audit['totals']['P0_logical']==86880 and audit['totals']['P0_generated']==68448),
         scoring=bool(logs['technical']['old_scoring_token_checks']>0 and logs['rows']==86880),statistics=False,
         external_verified=upstream,external_complete=bool(receipt['complete']))
def decide(p0,target):
    tech=technology(p0)
    print(tech,flush=True)
    assert all(v for k,v in tech.items()if k not in ['statistics','external_verified'])
    primary=stats12.Bank(wide(p0,'P0',True))
    x=stats12.run(primary,tech);y=second12.run(wide(p0,'P0'),tech)
    prior=stats12.compare(x,y)
    tech.update(statistics=prior['passed'])
    a=stats12.run(primary,tech,detailed=True);b=second12.run(wide(p0,'P0'),tech)
    result=stats12.compare(a,b)
    stats12_extra.write(a,target)
    save(target/'secondary.json',json.loads(stats12_extra.packed(b)))
    save(target/'verification.json',dict(flags=tech,proof=result,pre=prior,receipt=hfile(D/'P0.receipt.json'),created=utc()))
    print(a['verdict'],a['publication_potential'],a['triggers'],result,flush=True)
    pr=paths()
    zs={t:{str(j):hfile(D/'jobs'/job/f'i{j:02d}.json')for j,job in enumerate(v)}for t,v in pr.items()}
    assert all(zs[t][str(j)]==rd(D/rd(D/'P0.receipt.json')['folder']/'audit.json')['rows'][pr[t][j]][str(j)]for t in pr for j in range(48))
    gate=dict(**a['triggers'],primary={t:dict(enumerate(v))for t,v in pr.items()},source_sha=zs,initial=hfile(D/'P0.receipt.json'),locked=hfile(target/'primary.json'),scope='no change to P0',checked=result,time=utc())
    print('P1 gate',save(D/'P1.gate.json',gate))
def extensions(p0,p1,dest):
    g=rd(D/'P1.gate.json')
    assert hfile(p0.parent/'primary/primary.json')==g['locked']
    a=rd(p0.parent/'primary/primary.json')
    sub=[];z=[]
    if g['S'] or g['D']:
        sub=list(wide(p1,'P1',True))
        if g['S']:
            with datafile(p1,rd(p1/'score.receipt.json'),'additive.csv').open(encoding='utf-8-sig')as f:
                for r in csv.DictReader(f):z.append(dict(j=int(r['j']),impl=r['impl'],**{k:float(v)for k,v in r.items()if k not in ('j','impl')}))
    ex=stats12_p1.run(sub,z,a,wide(p0,'P0',True))
    stats12_p1.write(ex,dest)
    print('P1',g['D'],g['S'],ex.get('scored_endpoints_complete'),ex.get('scored_endpoints_ok'))
if __name__=='__main__':
 if sys.argv[1]=='primary':decide(D/sys.argv[2],D/sys.argv[3])
 else:extensions(D/sys.argv[2],D/sys.argv[3],D/sys.argv[4])
