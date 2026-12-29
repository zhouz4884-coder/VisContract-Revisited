"""Ordinary source interaction at strictly fixed logical payload. No new model action selected by score."""
import os,sys,time,math,json,hashlib
from pathlib import Path
from contextlib import contextmanager
import torch
import q9_run as qr
from q9_core import R,L,A,POST,H,D,save,digest,clock,tensor_id,code_page,io8,layout
CELLS=('00','10','01','11')
MODES=('grid','lock','wrong','mass')
def design(hold):
    table={'full':layout('F')}
    for ij in CELLS:
        i,j=map(int,ij)
        if hold and ij=='11':j=0
        x=['3']*L
        x[A[0]],x[A[1]]=('32','23')if i else('23','32')
        x[R]='32' if j else '23'
        table['grid'+ij]=tuple(x)
    table['after']=list(table['grid00']);table['after'][POST]='F';table['after']=tuple(table['after'])
    arms=[('full','full','natural','full')]
    for mode in MODES:
        for ij in CELLS:arms.append((mode+ij,'grid'+ij,'natural'if mode=='grid'else mode,'grid00'))
    arms.extend([('self','grid00','self','grid00'),('noop','grid00','noop','grid00'),
                 ('after','after','natural','after'),('dup','full','natural','full')])
    return table,arms
@contextmanager
def active(hold):
    old=qr.LAY,qr.ARMS
    table,arms=design(hold)
    qr.LAY=table;qr.ARMS=arms
    try:yield [a[0]for a in arms]
    finally:qr.LAY,qr.ARMS=old
def payload(p,base):
    # The two materials differ only in per-side bit precision. Reuse physically decoded buffers.
    tariff=dict(base['tariff'])
    for pair in ('23','32'):
        tariff[pair]=sum(qr.codec.rate(D,H,p.n,int(b))for b in pair)
        p.masks[pair]=p.masks['3']
        for bank in p.data:bank[pair]=[bank[b][j]for j,b in enumerate(pair)]
    table,_=design(False)
    bills={k:sum(tariff[t]for t in v)for k,v in table.items()}
    assert tariff['23']==tariff['32']
    assert len({bills['grid'+key]for key in CELLS})==1
    return bills
def shot(m,p,ids,hold):
    stats={}
    with active(hold)as names:
        ctl=qr.Attention(p,stats)
        z,_=ctl.run(m,ids,qr.tr.DynamicCache())
    z=dict(zip(names,z[:,0]))
    for a,b in [('full','dup'),('grid00','self'),('grid00','noop'),('grid00','lock00'),('grid00','wrong00'),('grid00','mass00')]:
        assert torch.equal(z[a],z[b]),(a,b)
    assert stats['qhash']['after']==stats['qhash']['grid00']
    assert all(torch.isfinite(t).all() for t in z.values())
    return z,stats
def terms(z,hold):
    lp=z['full'].double().log_softmax(-1);p=lp.exp()
    def loss(a):return float((p*(lp-a.double().log_softmax(-1))).sum())
    out={}
    for name in MODES:
        a,b,c=[z[name+t].double()for t in CELLS[:3]]
        plus=b+c-a
        l00,l10,l01,pred=[loss(t)for t in (a,b,c,plus)]
        d=dict(l00=l00,l10=l10,l01=l01,pred=pred,g0=l10-l00,g1_pred=pred-l01,
               Gkl=pred-l10-l01+l00,forecast_sha=tensor_id(plus))
        if not hold:
            value=loss(z[name+'11'])
            d.update(l11=value,g1=value-l01,gamma=value-l01-l10+l00,R=value-pred)
            assert abs(d['gamma']-d['Gkl']-d['R'])<1.e-8
        out[name]=d
    return out
def pair(m,p,ids,path):
    start=clock();x,s=shot(m,p,ids,True)
    pre=terms(x,True)
    labels=[k for k in x if not k.endswith('11')]
    commit=dict(pre=pre,hashes={k:tensor_id(x[k])for k in labels},history_sha=tensor_id(ids),
                length=ids.size(1),shapes=len(x),schedule=design(True))
    save(path,commit)
    # Persist the three-corner prediction before dispatching any true 11 intervention.
    pred_sha=digest(path);before_truth=time.time_ns()
    y,trace=shot(m,p,ids,False)
    assert all(torch.equal(x[k],y[k])for k in labels)
    assert trace['qhash']['grid00']==s['qhash']['grid00']
    exact=terms(y,False)
    assert all(all(exact[k][a]==b for a,b in pre[k].items())for k in MODES)
    return dict(history_sha=tensor_id(ids),forecast=pred_sha,before_truth_ns=before_truth,elapsed=clock()-start,
        top={k:int(v.argmax()) for k,v in y.items()},head=trace,grids=exact)
@torch.no_grad()
def main():
    job=Path(sys.argv[1]);ref=Path(sys.argv[2]);split=json.loads(Path('split.json').read_bytes())
    stage=sys.argv[3] if len(sys.argv)>3 else 'qwen'
    assert stage in ('smoke','qwen') and split['qwen']==split['dev'][:8]
    old=json.loads((ref/'env.json').read_bytes());assert old['indices']==split[stage] and old['stage']==stage
    assert old['driver']==digest(qr.__file__) and old['split']==digest('split.json')
    assert torch.cuda.device_count()==1
    stem=os.environ.get('Q9_DIALOG',str(qr.R8/'dialog96'))
    if not Path(stem+'.json').is_file():stem='dialog96'
    assert all(digest(stem+ext)==h for ext,h in old['inputs'].items())
    job.mkdir(exist_ok=False);t=time.perf_counter();m=qr.load()
    env=qr.env(m,stage,split[stage],stem)
    for key in ('indices','source','model','files','weights','core','codec','bits','dialog','inputs'):
        assert env[key]==old[key]
    env.update(equal=digest(__file__),source_env=digest(ref/'env.json'),source_run=ref.name,
               arms=design(False)[1],layouts=design(False)[0],placeholder=design(True)[0])
    save(job/'env.json',env)
    for j,ix in enumerate(split[stage]):
        torch.cuda.reset_peak_memory_stats();t0=clock()
        previous=ref/f'i{j:04d}.json';raw=json.loads(previous.read_bytes())
        i,src,im,qs=next(io8.cases(stem,ix,ix+1))
        assert raw['index']==i==ix and src==raw['src'] and [q['id']for q in qs]==raw['qids']
        p=qr.build(m,im);code=code_page(p)
        assert code['codes_sha']==raw['codes']['codes_sha'] and code['order_sha']==raw['codes']['order_sha']
        costs=payload(p,code);turns=[]
        for u,k in enumerate(('first','second')):
            answer=raw['first']['answers']['full']['text'] if u else None
            f,ts=qr.bind(m,p,im,qs[0]['q'],answer,qs[1]['q'] if u else None)
            assert tensor_id(ts)==raw[k]['history_sha']
            turns.append(pair(m,p,ts,job/f'pred{j:04d}_{u}.json'))
            turns[-1]['top_agree']=turns[-1]['top']['full']==raw[k]['diagnostic']['top']['full']
        out=dict(index=i,src=src,ref_sha=digest(previous),n=p.n,turns=turns,bytes=costs,seconds=clock()-t0,
                 peak=int(torch.cuda.max_memory_allocated()),codes_sha=code['codes_sha'])
        save(job/f'i{j:04d}.json',out)
        print('equal',i,round(out['seconds'],2),out['peak'],[y['top_agree']for y in turns],flush=True)
    print('completed',job.name,len(split[stage]),round(clock()-t,2),flush=True)
if __name__=='__main__':main()

