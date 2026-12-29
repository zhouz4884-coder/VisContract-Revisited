"""Reproduce only the pre-observed R10 QEight125 row j=33 (old page 40), no new arms or labels.

Run with R10-compatible dependencies available through PYTHONPATH. The only files read
are the pinned R10 allowlist/protocol, the original row metadata, that row's CF_LS LS
file, and the prompt entry from the old no-label dialog manifest. No scorer.
"""
from pathlib import Path
import hashlib,json,sys,time,math
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ALLOW='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
PROTOCOL='a8a8a4182ed1afdfb79cd0bdd4566f87ec81835bb1f6c1bbabfa30686b065649'

# Full file hash verified against the original manifest below; direct script prefix
# guard additionally restricts the input to R10's previously reported numerical case.
LOW_PREFIX='1ecc5af1'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def feed(p):
    assert p.is_relative_to(ROOT) and p.resolve(strict=True)==p and p.is_file(),p.name
    return p.read_bytes()
def jsonhash(x):return sha(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
def snapshot():
    base=ROOT/'R10'
    allowed=feed(base/'allow10.json');protocol=feed(base/'protocol.lock.json')
    assert sha(allowed)==ALLOW and sha(protocol)==PROTOCOL
    assert json.loads(protocol)['sources']['allow10.json']==ALLOW
    ids=json.loads(allowed)['dev']
    assert len(ids)==48 and ids[33]['i']==40
    d=base/'QEight125'
    record=feed(d/'i0033.json');a=json.loads(record)
    assert a['j']==33 and a['i']==40 and a['src']==ids[33]['src'] and a['qids']==ids[33]['qids']
    hid=a['layout_ids']['CF_LS']
    assert hid.startswith('6de36a78')
    rec=a['layout_cost'][hid][0];h=rec['sha']
    assert len(h)==64 and all(c in '0123456789abcdef'for c in h) and h.startswith(LOW_PREFIX)
    assert jsonhash(rec['layout'])==hid and rec['mode']=='LS'
    raw=feed(d/'page033'/(h+'.bin'))
    assert sha(raw)==h and len(raw)==rec['bytes']
    # R8's original dialog96 manifest holds prompts only; old labels never loaded here.
    meta=json.loads(feed(ROOT/'R8/dialog96.json'))[40]
    assert meta['index']==40 and meta['sha']==a['src'] and [x['id']for x in meta['qs']]==a['qids']
    old=a['results'][hid]['answers']
    assert old['cache00'][0]['y']==old['sdpa00'][0]['y']
    return a,hid,rec,old,raw,meta['qs'],sha(record)

def trajectory(m,p,kv,seq,kind,treatment,limit=4):
    """Capture real attention (or reproduce the alternate caller convention)."""
    assert kind in ('cached','injected') and treatment in ('none','zero','raw')
    assert kind=='cached'or treatment!='raw'
    c=m.tr.DynamicCache()
    if kind=='cached':
        for i,(k,v)in enumerate(kv):c.update(k,v,i)
        assert c.get_seq_length()==p.start
    registry=m.attention;op=m.native_op
    assert registry['sdpa'] is op
    x=torch.tensor([seq],device=m.device,dtype=torch.long);cur=0;tr=[];history=[];keys=[]
    hooks=[]
    def retain(i,name):
        def post(mod,inputs,output):
            if isinstance(output,tuple):output=output[0]
            obs[i][name]=output[0,-1].detach().clone()
        return post
    def intercept(mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;assert i==len(keys)
        assert not kw.get('sliding_window')and not kw.get('dropout')and not kw.get('softcap')
        assert math.isclose(kw['scaling'],128**-.5)
        if kind=='injected':
            k=torch.cat((kv[i][0],k),2);v=torch.cat((kv[i][1],v),2)
        assert k.shape==v.shape==(1,4,p.start+cur+x.size(1),128)
        if x.size(1)>1 or treatment=='zero':
            b,_,n,_,=q.shape
            mask=torch.zeros((b,1,n,k.size(2)),dtype=q.dtype,device=q.device)
            if n>1:mask[:,:,:,-n:]+=torch.full((n,n),-torch.inf,device=q.device).triu_(1)
        else:mask=None
        kw.pop('is_causal',None)
        y,w=op(mod,q,k,v,mask,is_causal=False,**kw)
        prefix=(k[:,:,:p.start]==kv[i][0]).all()&(v[:,:,:p.start]==kv[i][1]).all()
        keys.append(prefix)
        a=obs[i]
        for name,value in [('q',q),('k',k),('v',v)]:
            a[name]=value[0,:,-1].detach().clone()
        a['attn']=y[0,-1].detach().clone()
        return y,w
    if treatment!='raw':
        for i,layer in enumerate(m.lm.layers):
            hooks.extend((layer.self_attn.o_proj.register_forward_hook(retain(i,'o_proj')),layer.register_forward_hook(retain(i,'post'))))
        registry['sdpa']=intercept
    try:
        for step in range(limit):
            n=x.size(1);pos=p.start+p.delta+cur
            xyz=torch.arange(pos,pos+n,device=m.device).reshape(1,1,n).expand(3,1,n)
            mask=torch.ones(1,p.start+cur+n,device=m.device,dtype=torch.long) if kind=='cached' else None
            keys=[];obs=[{}for _ in range(28)]
            out=m.lm(input_ids=x,position_ids=xyz,attention_mask=mask,past_key_values=c,use_cache=True,return_dict=True)
            if treatment!='raw':
                assert len(keys)==28 and torch.stack(keys).all().item()
                history.extend(obs)
            c=out.past_key_values;cur+=n
            z=m.net.lm_head(out.last_hidden_state[:,-1:]).float()[0,0];v,i=z.topk(2);t=z.argmax()
            tr.append(dict(argmax=int(t),top=i.tolist(),gap=float(v[0]-v[1]),sha=sha(z.detach().cpu().numpy().tobytes()),logical=pos,visible=p.start+cur))
            x=t.view(1,1)
            if int(t)in m.ends:break
    finally:
        for hook in hooks:hook.remove()
        registry['sdpa']=op
    return tr,history

@torch.inference_mode()
def run(job):
    if not __debug__:raise RuntimeError("Run without -O")
    assert Path.cwd().resolve()==HERE and job.isascii()and job.isalnum()
    d=HERE/job;d.mkdir(exist_ok=False);t0=time.monotonic()
    torch.backends.cuda.matmul.allow_tf32=False
    a,hid,rec,old,raw,questions,record_sha=snapshot()
    import qq10 as q,codec10
    m=q.load();(end,kv),plan,logical=codec10.blocks(raw,m.rule)
    assert plan==rec['layout']and logical==a['s']+a['N']+a['delta']and end==a['s']+a['N']
    p=q.from_archive(m,a['s'],a['N'],a['delta'],a['src'])
    seq=q.suffix(p,questions[0]['q'],old['cache00'][0]['y']['text'],questions[1]['q'])
    assert jsonhash(seq)==old['cache00'][1]['history_sha']==old['sdpa00'][1]['history_sha']
    tr={};snap={}
    for kind,treatment in [('cached','raw'),('cached','none'),('cached','zero'),('injected','none'),('injected','zero')]:
        k=kind+'_'+treatment;tr[k],snap[k]=trajectory(m,p,kv,seq,kind,treatment)
    assert tr['cached_none']==tr['cached_raw']
    replay={}
    for r,ref in [('cached_raw','cache00'),('injected_zero','sdpa00')]:
        replay[r]=q.answer(m,[v['argmax']for v in tr[r]])==old[ref][1]['y']
    gaps={}
    order=['q','k','v','attn','o_proj','post']
    for k,rows in snap.items():
        if not rows:continue
        common=min(len(tr[k]),len(tr['cached_none']))
        first=next((j for j in range(common)if tr[k][j]['argmax']!=tr['cached_none'][j]['argmax']),None)
        n=28*((first+1)if first is not None else common)
        diffs=[torch.stack([(x[u].float()-y[u].float()).abs().max()for u in order]) for x,y in zip(snap['cached_none'][:n],rows[:n])]
        vals=torch.stack(diffs).cpu().tolist()
        gaps[k]=dict(fork=first,sites=[[i//28,i%28,*z]for i,z in enumerate(vals)if max(z)>0])
    result=dict(scope='R10 pre-observed page 40, only old second-question LS numerical regression',
            old_record=record_sha,old_layout=hid,file=rec['sha'],j=33,index=40,src=a['src'],history=jsonhash(seq),
            allow=ALLOW,protocol=PROTOCOL,rope_delta=p.delta,s=p.s,N=p.N,env=m.env,path=tr,old_match=replay,
            source=sha(Path(__file__).read_bytes()),fields=['step','reader',*order],differences=gaps,
            seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated())
    with (d/'trace.json').open('x',encoding='utf8')as f:json.dump(result,f,ensure_ascii=False,allow_nan=False)
    if not all(replay.values()):raise RuntimeError("historical endpoint differs; see trace.json")
    print('completed',job,gaps['injected_zero']['fork'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])