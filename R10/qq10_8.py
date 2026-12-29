"""B5 endpoint audit. Real LS/IP files. Same-branch histories. No data beyond base10's allow-list."""
import json,sys,time,math,hashlib,struct,argparse,gc
from pathlib import Path
import torch
import qq10 as q
from qq10_check import output,begin,finish

def sha_ids(x):
    return hashlib.sha256(json.dumps(list(x),separators=(',',':')).encode()).hexdigest()
def kl(a,b):
    x=a.double().log_softmax(-1);y=b.double().log_softmax(-1)
    return float((x.exp()*(x-y)).sum())
def td(z):
    p,i=z.float().topk(2,dim=-1)
    return dict(top=i.tolist(),gap=float(p[0]-p[1]))
def first_diff(a,b):
    n=0
    for x,y in zip(a['ids'],b['ids']):
        if x!=y:break
        n+=1
    return -1 if a['ids']==b['ids'] and a['eos']==b['eos'] else n
def names():
    return ['sdpa00','sdpa11','cache00','cache11','dense00','dense11']+[k+z for k in ('split','shift')for z in ('00','10','01','11')]
class Traced(q.Replay):
    def __init__(self,*a,**k):
        self.margins=[];super().__init__(*a,**k)
    def _step(self,*a,**k):
        z,c=super()._step(*a,**k)
        top,idx=z[0,-1].topk(2)
        self.margins.append(torch.stack([idx[0].float(),idx[1].float(),top[0]-top[1]]))
        return z,c
def no_hook(p,table,x,limit):
    """Use HF's own attention/cache path, with materialized memory and explicit 3-axis positions."""
    m=p.model;cache=m.tr.DynamicCache()
    assert m.attention['sdpa'] is m.native_op
    for i,(k,v) in enumerate(table):cache.update(k,v,i)
    assert cache.get_seq_length()==p.start
    past=0;seq=[];trace=[]
    ids=torch.tensor([x],device=m.device,dtype=torch.long)
    q._length(p,len(x),limit)
    for step in range(limit):
        length=ids.size(1);start=p.start+p.delta+past
        xyz=torch.arange(start,start+length,device=ids.device).reshape(1,1,-1).expand(3,1,-1)
        mask=torch.ones((1,p.start+past+length),dtype=torch.long,device=ids.device)
        y=m.lm(input_ids=ids,position_ids=xyz,attention_mask=mask,past_key_values=cache,use_cache=True,return_dict=True)
        cache=y.past_key_values;past+=length
        z=m.net.lm_head(y.last_hidden_state[:,-1:]).float()[0,0]
        if step==0:first=z.clone()
        u,j=z.topk(2)
        trace.append(torch.stack([j[0].float(),j[1].float(),u[0]-u[1]]))
        t=z.argmax();seq.append(int(t))
        if seq[-1]in m.ends:break
        ids=t.reshape(1,1)
    return first,q.answer(m,seq),trace,None

def launch(p,ls,ip,name,x,limit=24,audit=False):
    op,code=name[:-2],name[-2:]
    if op=='cache':return no_hook(p,(ls if code=='00'else ip),x,limit)
    if op=='sdpa':
        ctrl=Traced(p,[ls if code=='00'else ip])
    else:
        ctrl=Traced(p,[ls],alt_tables=[ip],codes=[code],kernel=op,audit=audit)
    z,y=ctrl.answer_rows([x],limit=limit)
    return z[0],y[0],ctrl.margins,ctrl.local_report()
def first_trace(rows):
    z=torch.stack(rows).cpu().tolist()
    return [[int(i),int(j),float(g)]for i,j,g in z]

def evaluate(p,ls,ip,branch,teacher,check):
    ans=[];starts=[];own=None
    for j in range(2):
        x=p.seq(j,own);fixed=p.histories()[j]
        logits,a,trace,obs=launch(p,ls,ip,branch,x,audit=check)
        assert torch.isfinite(logits).all()
        ref=logits if x==fixed else launch(p,ls,ip,branch,fixed,limit=1)[0]
        row=dict(y=a,suffix=len(x),common_len=len(fixed),history_sha=sha_ids(x),same_history=x==fixed,
            common_sha=sha_ids(fixed),first_sha=q.hash_tensor(logits),top=td(logits),trajectory=first_trace(trace),
            common_kl=kl(teacher[j],ref),common_argmax=int(ref.argmax()),audit=obs)
        own=a['text']
        ans.append(row);starts.append(logits)
    return ans,starts
def compare(rows,z,a,b):
    return [dict(turn=i,match=u['y']==v['y'],first_difference=first_diff(u['y'],v['y']),
                 same_history=u['history_sha']==v['history_sha'],
                 first_max_abs=float((x-y).abs().max())if u['history_sha']==v['history_sha']else None,
                 native_margin=u['top']['gap'],alternative_margin=v['top']['gap'])
            for i,(u,v,x,y)in enumerate(zip(rows[a],rows[b],z[a],z[b]),1)]
def arm(p,ls,ip,common,controls):
    answers={};logits={}
    for name in names():
        answers[name],logits[name]=evaluate(p,ls,ip,name,common,controls)
    diffs={}
    for endpoint in ('00','11'):
        for a,b in [('sdpa','cache'),('sdpa','dense'),('sdpa','split'),('sdpa','shift'),('dense','split'),('dense','shift')]:
            diffs[a+'_'+b+endpoint]=compare(answers,logits,a+endpoint,b+endpoint)
    for code in ('10','01','00','11'):
        diffs['split_shift'+code]=compare(answers,logits,'split'+code,'shift'+code)
    if controls:
        # Null swaps and true cross reads are not bypassed at the two endpoints.
        x=p.seq(0)
        base=logits['dense00'][0]
        for op in ['split','shift']:
            z,y,trace,local=launch(p,ls,ls,op+'10',x,limit=1,audit=True)
            diffs['sham_'+op]=dict(top=td(z),same=int(z.argmax())==int(base.argmax()),
                         max_abs=float((z-base).abs().max()),local=local)
        z,y,_,_=launch(p,ls,ip,'sdpa00',x)
        assert torch.equal(z,logits['sdpa00'][0]) and y==answers['sdpa00'][0]['y']
    return dict(answers=answers,checks=diffs)
def allocate(folder,sh,layout):
    import codec10 as c
    banks=[];records=[]
    for name in ('LS','IP'):
        x,t=c.store_one(sh,folder,layout,name)
        assert x[0]==sh.p.start and t['layout']==layout
        banks.append(x[1]);records.append(t)
    assert records[0]['bytes']==records[1]['bytes']
    for i,a in enumerate(layout):
        k=sh.raw[i,0,a[0],'LS'];v=sh.raw[i,0,a[0],'IP']
        front=2*q.H*q.D;after=front+2*q.H*sh.n
        assert len(k)==len(v) and k[:front]==v[:front] and k[after:]==v[after:]
    return banks,records

def full_reference(p,j):
    import base10 as b
    prompts=p.histories();im=b.image(j)
    logits=[];checks=[]
    for turn,x in enumerate(prompts):
        score,ans=q.Replay(p,[p.full]).answer_rows([x]);z=score[0]
        assert ans[0]==p.teacher()[turn]
        v,y,_,_=no_hook(p,p.full,x,24)
        f,s=q.bind(p,im,p.qs[0]['q'],p.teacher()[0]['text'] if turn else None,p.qs[1]['q']if turn else None)
        assert x==s
        raw=p.model.net(**f,use_cache=True,logits_to_keep=1,return_dict=True).logits[0,-1].float()
        native=q.native(p.model,f)
        checks.append(dict(replay=ans[0],hf_cache=y,native=native,first=td(z),
                 delta_hf=first_diff(ans[0],y),delta_native=first_diff(ans[0],native),
                 max_hf=float((z-v).abs().max()),max_native=float((z-raw).abs().max()),
                 kl_hf=kl(v,z),kl_native=kl(raw,z),history_sha=sha_ids(x)))
        logits.append(z)
    return logits,checks
@torch.no_grad()
def run_page(m,j,layouts,folder,cap,profile):
    import base10 as b, codec10 as c,dp10 as d
    state=begin()
    p=q.base(m,j)
    shelf=c.Shelf(p)
    banks={};receipt={};tags={};fee=set()
    for name,layout in layouts.items():
        assert len(layout)==28 and all(1<=v<=5 for pair in layout for v in pair)
        assert sum(map(sum,layout))==cap
        key=d.h(layout);tags[name]=key
        if key not in banks:
            banks[key],receipt[key]=allocate(folder,shelf,layout)
            for record in receipt[key]:
                fee.add(record['bytes']);assert record['cap']==cap
    assert len(fee)==1
    columns=shelf.columns
    del shelf
    q.enrich(p)
    teacher,checks=full_reference(p,j)
    out={}
    for key,(ls,ip) in banks.items():
        out[key]=arm(p,ls,ip,teacher,profile)
    info=b.W['dev'][j]
    return dict(j=j,i=p.idx,group=info['group'],src=p.src,qids=info['qids'],N=p.N,s=p.s,delta=p.delta,
              grid=p.grid.tolist(),bytes=fee.pop(),net=cap/56,layout_ids=tags,layout_cost=receipt,columns=columns,
              teacher=checks,results=out,same_layout=len(out)==1,resource=finish(state))
def main():
    import base10 as b,codec10 as c,dp10 as d
    ap=argparse.ArgumentParser()
    ap.add_argument('job');ap.add_argument('folder',help='Locked B1 pool directory, one rate.')
    ap.add_argument('--lo',type=int,default=0);ap.add_argument('--hi',type=int,default=48)
    ap.add_argument('--audit-all',action='store_true',help='Track FP32 tile errors and run sham on every page, not just first.')
    a=ap.parse_args()
    assert 0<=a.lo<a.hi<=len(b.W['dev'])==48
    folder=d.load(a.folder);meta=folder['meta']
    assert meta['tag']=='Q' and meta['codec']=='rot' and meta['rate'] in (1.25,1.5)
    assert folder['protocol']==b.digest('protocol.lock.json')
    other='Q_swap' if meta['rate']==1.25 else 'K2V1'
    layouts={k:folder['layouts'][k] for k in ['CF_LS',other]}
    if meta['rate']==1.25:
        assert layouts[other]==d.qwen_swap(meta,layouts['CF_LS'])
    else:assert layouts[other]==[[2,1]for _ in range(28)]
    path=output(a.job);start=time.monotonic()
    m=q.load()
    env=b.stamp(m);env.update(driver=q.digest(__file__),qcheck=q.digest(sys.modules['qq10_check'].__file__),
        codec=q.digest(c.__file__),dp=q.digest(d.__file__),base=q.digest(b.__file__),adapter=q.digest(q.__file__),
        limits=[a.lo,a.hi],layouts=layouts,meta=meta,pool=q.digest(q.regular(Path(a.folder)/'pool.lock.json')),
        local=q.digest(q.regular(Path(a.folder)/'predictions.lock.json')),all_controls=a.audit_all,branches=names())
    b.write(path/'env.json',env)
    for offset,j in enumerate(range(a.lo,a.hi)):
        rec=run_page(m,j,layouts,path/f'page{j:03d}',int(meta['rate']*56),offset==0 or a.audit_all)
        b.write(path/f'i{offset:04d}.json',rec)
        print('page',j,rec['i'],rec['bytes'],rec['resource'],flush=True)
    print('completed',a.job,a.hi-a.lo,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()

