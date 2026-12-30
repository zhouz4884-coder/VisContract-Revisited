"""Mechanical audit of unscored P0 and P1 logical receipts. No answer labels."""
from guard12 import *
from design12 import *
from queue12 import events
import math
import numpy as np,csv,gzip
def put_csv(p,values):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    use=gzip.open if p.name.endswith('.gz')else open
    with use(p,'xt',encoding='utf-8-sig',newline='')as f:
        a=csv.DictWriter(f,list(dict.fromkeys(k for v in values for k in v)))
        a.writeheader();a.writerows(values)
def natural(r):
    if r['panel']=='B'and (r['background']=='ISO'or r['decoder']=='T'):return False
    return r['impl']=='native'
def expected(t,stage):
    typ='P0' if stage=='cross'else stage
    return {name(r):r for co in codeclist(t)for r in rows(t+'_'+co,typ)}
def validate(job,j,stage,tag,ledger=False):
    y=D/'jobs'/job;file=y/f'i{j:02d}.json';done=rd(y/f'i{j:02d}.done.json')
    z=rd(fileok(file,done['sha']))
    assert z['stage']==stage and z['j']==j and z['tag']==tag and z['job']==job
    assert z['env']==hfile(y/'env.json')
    env=rd(y/'env.json')
    assert env['lock']==hfile(D/'execution.lock.json')
    assert int(DEVICE[tag] if stage!='cross'else 1-DEVICE[tag])==next(s['card']for s in events()if s['job']==job and s['stage']=='start')
    assert z['src']==W['dev'][j]['src']and z['qids']==W['dev'][j]['qids']
    assert z['history']==rd(D/'audit/preflight.json')['models'][tag]['dev'][j]['histories']
    want=expected(tag,stage)
    assert len(want)>0 and set(want)==set(done['actions']) and done['n']==len(want)
    data={};phys=0;diagnostics=[]
    for cell,c in z['cells'].items():
        if stage=='P0' and not cell.endswith('kivi'):
            for lay,g in c['geometry'].items():
                path=y/'geo'/cell/f'j{j:02d}'/(lay+'.npz')
                if ledger:fileok(path,g['sha'])
                assert g['j']==j and g['cell']==cell
        if stage in ('P0','cross')and cell.endswith('rot'):
            assert len(c['checks'])==4*GNUM[tag]
            for token,items in c['checks'].items():
                assert set(items)=={'P','G'}
                assert all(max(q['err64'])<=1.e-10 for q in items.values())
        for k,item in c['records'].items():
            assert k in want and k not in data and want[k]['cell']==cell and key(item)==done['actions'][k]
            if ledger:
                assert key(rd(y/'parts'/f'j{j:02d}'/(k+'.json')))==done['actions'][k]
            r=want[k];a=item['record'];data[k]=item;phys+=item['alias']is None
            assert a['fixed_history']==z['history']and a['tag']==tag and len(a['kl'])==len(a['kl64'])==2
            assert all(math.isfinite(x)and x>=-1e-5 for x in a['kl'])
            if generate(r):
                assert a['hist'][0]==z['history'][0]
                assert len(a['sequence'])==2 and len(a['sha'])==3
                if j in (0,24):assert a['retokenized']
                for w,t in zip(a['sequence'],('first','own')):
                    u=a[t]
                    assert 1<=len(w['ids'])==w['length']==len(w['top'])==len(u['ids'])+int(u['eos'])<=24
                    assert u['eos']or len(u['ids'])==24
                    assert all(s>=0 and (tt==i or s==0)for tt,(i,ii,s)in zip(w['ids'],w['top']))
            else:assert 'first'not in a and len(a['sha'])==2
            if r['panel']=='B':assert len(a['KL_T'])==2
            if r['panel']in ('C1','C2'):
                q=a['tracecheck'];mx=q['max'];assert mx['visibility']==0 and mx['fp32_ratio']<=1 and mx['identity_ratio']<=1
                assert q['calls']==len(q['readers'])*(sum(s['length']for s in a['sequence'])+1)
            if item['alias']is not None:
                a0=c['records'][item['alias']]
                assert a0['alias']is None and all(item['charge'][f]==a0['charge'][f]for f in ('sha','bytes','effective_blocks','shift','method'))
                assert all(a[k0]==a0['record'][k0]for k0 in ['sha','kl','hist'])
    assert set(data)==set(want)
    return z,data,dict(job=job,j=j,stage=stage,tag=tag,n=len(data),unique=phys,elapsed=z['elapsed'],peak=z['peak'],page=done['sha'],index=hfile(y/f'i{j:02d}.done.json'),bank=z['bank'],archive=z['archive'])
def cross(mapping,label='cross'):
    status=[];issues=[]
    for tag,v in mapping.items():
        for j in [0,24]:
            x,a,l=validate(v['main'],j,'P0',tag)
            y,b,m=validate(v['cross'],j,'cross',tag)
            assert x['history']==y['history'] and set(a)==set(b)
            for k,r in expected(tag,'P0').items():
                p=a[k];q=b[k];z=p['record'];w=q['record']
                common=['sha','effective_blocks','bytes','method','shift']
                qty=all(p['charge'][c]==q['charge'][c]for c in common)
                same=all(z.get(e)==w.get(e)for e in ('first','own','hist'))and [a['ids']for a in z.get('sequence',[])]==[a['ids']for a in w.get('sequence',[])]
                logits=z['sha']==w['sha']
                delta=max(abs(g-h)for g,h in zip(z['kl'],w['kl']))
                check=dict(tag=tag,j=j,name=k,sha=qty,answers=same,logits=logits,kl_max=delta)
                if not (qty and same and delta<1.e-8):issues.append(check)
                status.append(check)
            print('cross',tag,j,len(a),len(issues),flush=True)
    put_csv(D/'audit'/(label+'.csv'),status)
    result=dict(tags=mapping,passed=not issues,total=len(status),errors=issues,max_kl=max(r['kl_max']for r in status),logits=sum(r['logits']for r in status),at=utc(),execution=hfile(D/'execution.lock.json'))
    print('cross complete',result['total'],len(issues),result['max_kl'])
    save(D/'audit'/(label+('.pass.json'if not issues else'.failed.json')),result)
    assert not issues
if __name__=='__main__':cross(rd(D/sys.argv[1]),sys.argv[2])
