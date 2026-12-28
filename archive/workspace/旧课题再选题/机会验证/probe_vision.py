"""Matched independent question replay. Selection and summaries have access to full prefix, cost NOT matched."""
from pathlib import Path
import itertools, torch, math, os, json, sys, platform, time, hashlib, argparse
import numpy as np
from PIL import Image
from importlib.metadata import version
from transformers import AutoProcessor, DynamicCache, Qwen3VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
D=Path(os.environ.get("DISK",Path(__file__).resolve().parents[2]))
dt=torch.bfloat16
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=1)+'\n');t.replace(p)
def data(start,n,src):
    if src=='doc':
        dd=D/'VLAtest/VisContract_P14_2/results/p166_docvqa_hash_grouped_inputs/calibration'
        fp=dd/'docvqa_samples.jsonl'
    else:
        fp=Path(src);dd=fp.parent
    rows=[json.loads(x) for x in fp.read_text().splitlines() if x.strip()]
    groups={}
    for row in rows:groups.setdefault(row['image_id'],[]).append(row)
    assert len(groups)>=n+start,(len(groups),n,start)
    for iid,group in sorted(groups.items())[start:start+n]:
        assert len(group)>=2
        group=group[:3]
        path=dd/group[0]['image_path']
        assert all(x['image_sha256']==group[0]['image_sha256'] for x in group)
        assert sha(path)==group[0]['image_sha256']
        yield iid,Image.open(path).convert('RGB'),group
def observe(mod,q,k,v,attention_mask=None,*a,**kw):
    mask=attention_mask
    # Exact original SDPA operation, no change of backend.
    z=original(mod,q,k,v,mask,*a,**kw)
    if hasattr(mod,'layer_idx') and mod.layer_idx is not None and q.ndim==4 and q.shape[2]==capture.get('length',-1):
        assert mask is not None and mask.ndim==4
        B,H,L,E=q.shape; A=k.shape[1]; s,e=capture['range']
        assert B==1 and k.shape[-2]==e+L
        # Mean attention over query tokens and the GQA group. Original visual RoPE.
        qg=q.float().reshape(A,H//A,L,E)
        kg=k[0].float()[:,None,:,:]
        logits=(qg@kg.transpose(-1,-2))*kw.get('scaling',E**-0.5)
        score=(logits+mask.float()).softmax(-1)[...,s:e].mean((1,2))
        assert mod.layer_idx not in capture['scores']
        capture['scores'][mod.layer_idx]=score
    if capture.get('check_mask',False) and hasattr(mod,'layer_idx') and mod.layer_idx==0:
        assert mask.shape==capture['shape'] and torch.equal(mask,capture['m'])
        capture['checked']+=1
    return z
capture={};original=ALL_ATTENTION_FUNCTIONS['sdpa']
def prompt(image,q):
    text='Answer the question using just the requested short answer. Do not give any explanation.\n'+q
    chat=[dict(role='user',content=[dict(type='image'),dict(type='text',text=text)])]
    s=proc.apply_chat_template(chat,add_generation_prompt=True,tokenize=False)
    f=proc(text=[s],images=[image],padding=False,return_tensors='pt')
    f={k:(v.to('cuda',dt) if v.is_floating_point() else v.cuda()) for k,v in f.items() if k!='token_type_ids'}
    ids=f['input_ids']
    p,_=net.model.get_rope_index(input_ids=ids,image_grid_thw=f['image_grid_thw'],attention_mask=f.get('attention_mask'))
    z=torch.where(ids[0]==net.config.image_token_id)[0]
    s=int(z[0]);e=int(z[-1])+1
    assert len(z)==e-s and torch.equal(p[0,:,e:],p[1,:,e:]) and torch.equal(p[0,:,e:],p[2,:,e:])
    return f,p,s,e
def image_cache(f,p,e):
    z=net.model(input_ids=f['input_ids'][:,:e],pixel_values=f['pixel_values'],
        image_grid_thw=f['image_grid_thw'],position_ids=p[:,:,:e],use_cache=True)
    c=[(k,v) for k,v in [z.past_key_values[i] for i in range(LAY)]]
    assert all(x.shape[2]==e for pair in c for x in pair)
    return c
def encode_batch(ids,p,cache,arms,B,s,e,tokens,record=False,audit=False):
    bs=len(arms);N=e-s;T=ids.shape[-1]
    assert tokens>=1
    c=DynamicCache()
    for idx,(k,v) in enumerate(cache):c.update(k,v,idx)
    assert c.get_seq_length()==s+B
    bias=torch.zeros((bs,1,1,s+B),device='cuda',dtype=dt)
    for i,n in enumerate(arms):
        if n.endswith('_mean') or n.endswith('_mean2'):
            bias[i,0,0,-1]=math.log(N-B+1)+(math.log(2) if n.endswith('_mean2') else 0)
        if n=='blind':bias[i,0,0,s:]=-float('inf')
    if record:
        assert bs==1 and B==N
        capture.update(length=T,range=(s,e),scores={})
    inp=ids.expand(bs,-1)
    pos=p.expand(-1,bs,-1)
    outputs=[];logits0=None;done=torch.zeros(bs,dtype=torch.bool,device='cuda')
    for j in range(tokens):
        w=inp.shape[-1]
        # Explicit causal mask + log multiplicity at one summary slot.
        mask=inp.new_zeros((bs,1,w,c.get_seq_length()+w),dtype=dt)
        mask[:,:,:,:s+B]=bias
        if w>1:mask[:,:,:,-w:]=torch.full((w,w),-float('inf'),device='cuda',dtype=dt).triu_(1)
        if audit:capture.update(check_mask=True,m=mask,shape=mask.shape,checked=0)
        z=lm(input_ids=inp,position_ids=pos,attention_mask=mask,
              past_key_values=c,use_cache=True,return_dict=True)
        if audit:
            assert capture['checked']==1
            capture['check_mask']=False
        if j==0 and record:capture.pop('length')
        logits=net.lm_head(z.last_hidden_state[:,-1,:]).float()
        if j==0:
            assert torch.isfinite(logits).all()
            logits0=logits
        inp=logits.argmax(-1,keepdim=True)
        outputs.append(inp[:,0])
        done|=(inp==eos[None,:]).any(-1)
        if bool(done.all()):break
        pos=pos[:,:,-1:]+1
    outs=torch.stack(outputs,dim=1).tolist()
    preds={}
    for arm,seq in zip(arms,outs):
        cut=next((i for i,t in enumerate(seq) if t in stop),len(seq))
        toks=seq[:cut]
        preds[arm]=dict(ids=toks,text=proc.tokenizer.decode(toks,skip_special_tokens=True).strip(),
                          eos=cut<len(seq),term=seq[cut] if cut<len(seq) else None)
    if record:
        assert len(capture['scores'])==LAY
        scores=torch.stack([capture['scores'][i] for i in range(LAY)])
        assert torch.isfinite(scores).all()
        capture.pop('scores')
    else:scores=None
    return preds,scores,logits0
def rank(a,sm):
    return torch.nn.functional.avg_pool1d(a,sm,stride=1,padding=sm//2,count_include_pad=False) if sm>1 else a
def index(v):return torch.argsort(v,dim=-1,descending=True,stable=True)
def sets(old,cur,B,smooth,seed):
    L,A,N=old.shape
    f=rank(old,smooth);g=rank(cur,smooth);d=max(1,B//16)
    oi=index(f)[...,:B];ci=index(g)[...,:B]
    inside=torch.zeros_like(f,dtype=torch.bool).scatter_(-1,oi,True)
    kept=oi.gather(-1,index(g.gather(-1,oi)))
    new=index(g.masked_fill(inside,-torch.inf))[...,:d]
    rand=torch.rand(old.shape,generator=torch.Generator(device='cuda').manual_seed(seed),device='cuda')
    random=index(rand.masked_fill(inside,-torch.inf))[...,:d]
    uniform=((torch.arange(B,device='cuda')+.5)*N/B).long().view(1,1,-1).expand(L,A,-1)
    swap=torch.cat((kept[...,:B-d],new),-1)
    mix=torch.cat((kept[...,:B-d-1],new),-1)
    table={'old':oi,'old_mean':oi[...,:B-1],'old_mean2':oi[...,:B-1],
           'swap':swap,'swap_mean':mix,'swap_mean2':mix,'random':torch.cat((kept[...,:B-d],random),-1),
           'uniform':uniform,'current':ci,'current_mean':ci[...,:B-1],
           'current_mean2':ci[...,:B-1],'blind':oi,'old_repeat':oi}
    coverage={};prev=(inside.gather(-1,ci).float().mean()).item()
    def cov(ids):
        return float((cur.gather(-1,ids).sum(-1)/cur.sum(-1).clamp_min(1e-30)).mean())
    for k in ['old','swap','random','uniform','current']:
        coverage[k]=cov(table[k])
    return table,dict(B=B,N=N,d=d,intersection=prev,coverage=coverage)
def compact(cache,table,B,s,e):
    # Static selected true K,V and (optional) mean of the *remaining* actual post-RoPE K and V.
    arms=list(table)
    ids=torch.stack([torch.nn.functional.pad(t.sort(-1).values,(0,B-t.shape[-1])) for t in table.values()])
    short=torch.as_tensor([t.shape[-1]==B-1 for t in table.values()],device='cuda')
    assert ids.shape[1]==LAY and B<e-s
    assert all(t.shape[-1]==B-int(k.endswith(('_mean','_mean2'))) for k,t in table.items())
    assert not bool((ids[~short].sort(-1).values.diff(dim=-1)==0).any())
    assert not bool((ids[short,...,:-1].diff(dim=-1)==0).any())
    def gather(x,i):
        v=x[:,:,s:e,:];a=v.expand(len(arms),-1,-1,-1)
        r=a.gather(2,ids[:,i,:,:,None].expand(-1,-1,-1,x.shape[-1]))
        mu=(v.sum(2,dtype=torch.float32)-r[short,:,:-1,:].sum(2,dtype=torch.float32))/(e-s-B+1)
        r[short,:,-1,:]=mu.to(dt)
        return torch.cat([x[:,:,:s,:].expand(len(arms),-1,-1,-1),r],2)
    return [(gather(k,i),gather(v,i)) for i,(k,v) in enumerate(cache)]
def native_check(f):
    ALL_ATTENTION_FUNCTIONS['sdpa']=original
    try:
        y=net.generate(**f,max_new_tokens=args.tokens,do_sample=False,num_beams=1)
        ids=y[0,f['input_ids'].shape[1]:].tolist()
        return [x for x in itertools.takewhile(lambda x:x not in stop,ids)]
    finally:ALL_ATTENTION_FUNCTIONS['sdpa']=observe
def runone(iid,img,group,idx):
    f,p,s,e=prompt(img,group[0]['question']);N=e-s
    prefix=image_cache(f,p,e)
    suf=f['input_ids'][:,e:]
    _,old,_=encode_batch(suf,p[:,:,e:],prefix,['orig'],N,s,e,1,True,idx==0)
    rows=[]
    for qi,row in enumerate(group[1:]):
        f2,p2,s2,e2=prompt(img,row['question'])
        assert (s,e)==(s2,e2) and torch.equal(f['input_ids'][:,:e],f2['input_ids'][:,:e])
        assert torch.equal(p[:,:,:e],p2[:,:,:e]) and torch.equal(f['pixel_values'],f2['pixel_values'])
        xs=f2['input_ids'][:,e:];ps=p2[:,:,e:]
        preds,cur,head=encode_batch(xs,ps,prefix,['full'],N,s,e,args.tokens,True,idx==0)
        ctl={}
        if idx<args.audit:
            same,_,h2=encode_batch(xs,ps,prefix,['full'],N,s,e,args.tokens)
            ctl.update(repeat=same==preds,first_logits_equal=torch.equal(head,h2))
            assert ctl['repeat'] and ctl['first_logits_equal']
            g=native_check(f2)
            ctl.update(native=g,native_match=g==preds['full']['ids'])
        measurements={}
        for frac in args.fracs:
            B=max(4,int(N*frac));table,info=sets(old,cur,B,args.pool,20261227+idx*2+qi)
            cache=compact(prefix,table,B,s,e)
            out,_,h=encode_batch(xs,ps,cache,list(table),B,s,e,args.tokens,False,idx==0)
            info['duplicate_equal']=out['old']==out['old_repeat']
            info['duplicate_logits']=torch.equal(h[0],h[-1])
            assert info['duplicate_equal'] and info['duplicate_logits']
            if idx==0 and qi==0:
                subset={k:table[k] for k in ('old','current','swap_mean','blind')}
                check,_,_=encode_batch(xs,ps,compact(prefix,subset,B,s,e),list(subset),B,s,e,args.tokens,False,True)
                info['batch_shape_match']={k:out[k]==check[k] for k in subset}
            del out['old_repeat']
            measurements[str(frac)]=dict(**info,preds=out)
            del cache
        rows.append(dict(key=row['sample_id'],prompthash=hashlib.sha256(xs.cpu().numpy().tobytes()).hexdigest(),
                         full=preds['full'],control=ctl,measurements=measurements))
    return dict(iid=iid,im_sha=group[0]['image_sha256'],original=group[0]['sample_id'],n=N,rows=rows)
@torch.inference_mode()
def main():
    global args,net,proc,lm,LAY,eos,stop
    ap=argparse.ArgumentParser()
    ap.add_argument('output');ap.add_argument('--model',choices=['q3','q25'],default='q3')
    ap.add_argument('--n',type=int,default=60);ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--audit',type=int,default=6);ap.add_argument('--tokens',type=int,default=24)
    ap.add_argument('--pixels',type=int,default=1048576);ap.add_argument('--pool',type=int,default=5)
    ap.add_argument('--fracs',type=float,nargs='+',default=[.125,.34375])
    ap.add_argument('--source',default='doc')
    args=ap.parse_args();o=Path(args.output);o.mkdir(exist_ok=False)
    torch.manual_seed(20261227);np.random.seed(20261227);t=time.time()
    m,cls={'q3':('Qwen3-VL-4B-Instruct',Qwen3VLForConditionalGeneration),
           'q25':('Qwen2.5-VL-7B-Instruct',Qwen2_5_VLForConditionalGeneration)}[args.model]
    d=D/'VLAtest/baseline_matrix_v3/data/models'/m
    pa=[x.parent for x in d.glob('*/config.json')];assert len(pa)==1;d=pa[0]
    params=dict(args=vars(args),model=m,revision=d.name,dtype=str(dt),python=sys.version,
       system=platform.platform(),pkgs={p:version(p) for p in ('torch','transformers','numpy','pillow')},
       cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
       source=sha(__file__),configs={f.name:sha(f) for f in d.glob('*.json')},
       size={f.name:f.stat().st_size for f in d.glob('*.safetensors')})
    write(o/'env.json',params)
    proc=AutoProcessor.from_pretrained(str(d),local_files_only=True,max_pixels=args.pixels)
    net=cls.from_pretrained(str(d),local_files_only=True,use_safetensors=True,dtype=dt,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    lm=net.model.language_model;LAY=len(lm.layers)
    stop=net.generation_config.eos_token_id
    if isinstance(stop,int):stop=[stop]
    eos=torch.tensor(stop,device='cuda')
    ALL_ATTENTION_FUNCTIONS['sdpa']=observe
    print('loaded',m,round(time.time()-t,2),flush=True)
    try:
        for i,(iid,img,g) in enumerate(data(args.start,args.n,args.source)):
            start=time.time();row=runone(iid,img,g,i)
            write(o/f'i{args.start+i:04d}.json',row)
            print(i+1,row['n'],round(time.time()-start,2),round(time.time()-t,2),
                  'native controls',[u['control'].get('native_match') for u in row['rows']],flush=True)
    finally:ALL_ATTENTION_FUNCTIONS['sdpa']=original
    print('completed',args.n,flush=True)
if __name__=='__main__':main()
