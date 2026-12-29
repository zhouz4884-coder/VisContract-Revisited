"""Local Qwen diagnostic. No network and no labels. Run in R9; one CUDA device visible."""
from q9_core import *
import q9_core as core
import transformers as tr
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as ATT
from PIL import Image
NATIVE=ATT['sdpa']
MODEL_SHA='f5051523300145f66de080765c06bd8080350c15692c096d2c38e73fe9d03099'
REV='cc594898137f460bfe9f0759e9844b3ce807cfb5'
def load():
    mp=Path(os.environ.get('Q9_MODEL',str(Path(os.environ.get('DISK','.'))/'VLAtest/baseline_matrix_v3/data/models/Qwen2.5-VL-7B-Instruct'/REV)))
    assert mp.exists() and tr.__version__=='4.57.6'
    proc=tr.AutoProcessor.from_pretrained(str(mp),local_files_only=True,max_pixels=3072*28*28)
    net=tr.Qwen2_5_VLForConditionalGeneration.from_pretrained(str(mp),local_files_only=True,use_safetensors=True,
        torch_dtype=DT,device_map={'':'cuda:0'},attn_implementation='sdpa').eval().requires_grad_(False)
    lm=net.model.language_model;cfg=net.config.text_config
    modsha=digest(inspect.getfile(type(net)));assert modsha==MODEL_SHA
    assert len(lm.layers)==L and cfg.num_key_value_heads==H and cfg.hidden_size//cfg.num_attention_heads==D
    assert cfg.num_attention_heads==28 and not getattr(cfg,'use_sliding_window',False)
    assert not getattr(cfg,'num_kv_shared_layers',0)
    ls=list(lm.layers)
    assert all(i==layer.self_attn.layer_idx for i,layer in enumerate(ls))
    for proj in ('k_proj','v_proj'):
        assert len({getattr(m.self_attn,proj).weight.data_ptr() for m in ls})==L
    eos=net.generation_config.eos_token_id;ends=eos if isinstance(eos,list)else [eos]
    return SimpleNamespace(net=net,proc=proc,lm=lm,ends=ends,marker=net.config.image_token_id,mp=mp,source=modsha)
def make(m,im,q1,answer=None,q2=None):
    txt=m.proc.apply_chat_template(io8.turns(q1,answer,q2),tokenize=False,add_generation_prompt=True)
    vals=m.proc(text=[txt],images=[im],return_tensors='pt')
    f={k:(v.to('cuda',DT)if v.is_floating_point()else v.cuda())for k,v in vals.items() if torch.is_tensor(v)and k!='token_type_ids'}
    ids=f['input_ids'];idx=torch.where(ids[0]==m.marker)[0]
    s=int(idx[0]);cut=int(idx[-1])+1
    assert ids.size(0)==1 and int(f['attention_mask'].min())==1 and len(idx)==cut-s and cut<ids.size(1)
    assert int(ids[0,cut])==m.proc.tokenizer.convert_tokens_to_ids('<|vision_end|>')
    pos=m.net.model.get_rope_index(input_ids=ids,image_grid_thw=f['image_grid_thw'],attention_mask=f['attention_mask'])[0]
    start=int(pos[0,0,cut]);assert pos.size(0)==3 and torch.equal(pos[:,:,cut:],torch.arange(start,start+ids.size(1)-cut,device=ids.device)[None,None].expand(3,1,-1))
    assert ids.size(1)+24<m.net.config.text_config.max_position_embeddings
    return f,s,cut,pos,start
@torch.no_grad()
def build(m,im):
    f,s,cut,positions,start=make(m,im,'')
    seen=[]
    def emb(mod,args,kw):
        a=kw['inputs_embeds'];seen.append(a[0,s:cut].detach().float().clone())
    h=m.lm.register_forward_pre_hook(emb,with_kwargs=True)
    feed={k:(v[:,:cut].contiguous()if k in ('input_ids','attention_mask')else v)for k,v in f.items()}
    feed['position_ids']=positions[:,:,:cut].contiguous()
    try:out=m.net.model(**feed,use_cache=True,return_dict=True)
    finally:h.remove()
    bank=[tuple(out.past_key_values[i][:2])for i in range(L)]
    assert len(seen)==1 and len(bank)==L and all(tuple(x.shape)==(1,H,cut,D) for p in bank for x in p)
    assert len({x.data_ptr()for p in bank for x in p})==2*L
    return SimpleNamespace(n=cut-s,s=s,cut=cut,start=start,bank=bank,emb=seen[0],pos=feed['position_ids'],
        ids=feed['input_ids'],grid=f['image_grid_thw'],pixels=f['pixel_values'])
def bind(m,p,im,q1,ans=None,q2=None):
    f,s,cut,pos,start=make(m,im,q1,ans,q2)
    assert (s,cut,start)==(p.s,p.cut,p.start)
    assert torch.equal(f['input_ids'][:,:cut],p.ids) and torch.equal(pos[:,:,:cut],p.pos)
    assert torch.equal(f['image_grid_thw'],p.grid) and torch.equal(f['pixel_values'],p.pixels)
    return f,f['input_ids'][:,cut:].contiguous()
class Attention:
    def __init__(self,p,stats=None,inject=False):
        self.p=p;self.stats=stats;self.inject=inject
        self.layers=[]
        for i in range(L):
            labels=[LAY[y[1]][i]for y in ARMS]
            self.layers.append((labels,torch.stack([p.masks[k]for k in labels])))
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;self.visits+=1;assert i==self.visits-1
        p=self.p;B,h,n,d=q.shape
        assert (B,h,d)==(len(ARMS),28,D) and k.shape==v.shape and k.size(1)==H and k.size(2)==self.history+n
        names,mask=self.layers[i]
        def cat(side,cur):
            pre=p.bank[i][side][:,:,:p.s].expand(B,-1,-1,-1)
            x=torch.cat([p.data[i][key][side]for key in names],0)
            return torch.cat((pre,x,cur),2)
        K=cat(0,k);V=cat(1,v)
        m=torch.zeros(B,1,n,K.size(2),device=q.device,dtype=q.dtype)
        m[:,:,:,p.s:p.cut]=mask[:,None,None,:]
        if n>1:m[:,:,:,-n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device=q.device).triu_(1)
        kw.pop('is_causal',None)
        assert not kw.get('sliding_window',None)
        y,w=NATIVE(mod,q,K,V,m,is_causal=False,**kw)
        if i==R and self.history==0:
            assert y.shape==(B,n,h,d)and not kw.get('dropout',0)
            y=intervene(q,K,V,mask,y,p.s,p.cut,kw['scaling'],ARMS,self.stats)
            if self.inject:
                self.leaf=torch.zeros_like(y,requires_grad=True)
                y=y+self.leaf
        return y,w
    def run(self,m,ts,cache=None,hist=0,last=1):
        x=ts.expand(len(ARMS),-1);self.history=hist;self.visits=0
        z=torch.arange(self.p.start+hist,self.p.start+hist+x.size(1),device=x.device).view(1,1,-1).expand(3,len(ARMS),-1)
        ATT['sdpa']=self
        try:
            h=m.lm(input_ids=x,past_key_values=cache,position_ids=z,use_cache=cache is not None,return_dict=True)
            logits=m.net.lm_head(h.last_hidden_state[:,-last:]).float()
        finally:ATT['sdpa']=NATIVE
        assert self.visits==L
        return logits,h.past_key_values
def metrics(z):
    assert torch.isfinite(z).all()
    logp=z.double().log_softmax(-1);pref=logp[0].exp()
    def loss(x):return float((pref*(logp[0]-x.double().log_softmax(-1))).sum())
    losses=(pref*(logp[0]-logp)).sum(-1).tolist()
    for i,j in [('full','dup'),('u33','u33_self'),('u33','u33_noop'),('u33','grid11'),('grid00','lock00'),('grid00','mass00'),('grid00','wrong00')]:
        assert torch.equal(z[INDEX[i]],z[INDEX[j]]),(i,j)
    grid={}
    for mode in ('grid','lock','mass','wrong'):
        ix=[INDEX[mode+ij]for ij in ('00','10','01','11')]
        l00,l10,l01,l11=[losses[i]for i in ix]
        a,b,c,d=[z[i].double()for i in ix]
        pred=loss(b+c-a)
        gamma=(l11-l01)-(l10-l00)
        gl=pred-l10-l01+l00;res=l11-pred
        assert math.isclose(gamma,gl+res,abs_tol=1e-9)
        grid[mode]=dict(loss=[l00,l10,l01,l11],g0=l10-l00,g1=l11-l01,gamma=gamma,Gkl=gl,R=res,pred=pred)
    return dict(grid=grid,loss=dict(zip(NAMES,losses)),top=dict(zip(NAMES,z.argmax(-1).tolist())),hash=tensor_id(z))

def render(m,seq):
    n=next((j for j,c in enumerate(seq)if c in m.ends),len(seq))
    return dict(ids=seq[:n],eos=n<len(seq),text=m.proc.tokenizer.decode(seq[:n],skip_special_tokens=True).strip())
@torch.no_grad()
def gen(m,p,ids,keep=None):
    qo=Attention(p,{} if keep is None else None)
    t0=clock();out=[];cache=tr.DynamicCache();x=ids;past=0
    active=list(range(len(ARMS)))if keep is None else [INDEX[k]for k in keep]
    stop=torch.tensor(m.ends,device=ids.device);done=torch.zeros(len(ARMS),device=ids.device,dtype=torch.bool)
    for step in range(24):
        z,cache=qo.run(m,x,cache,past)
        past+=x.size(1)
        if not step:first=z[:,0].clone();tt=clock()
        x=z[:,0].argmax(-1,keepdim=True);out.append(x[:,0]);done|=(x==stop[None]).any(-1)
        if bool(done[active].all()):break
    elapsed=clock()-t0
    seq=torch.stack(out,dim=1).tolist()
    rows={NAMES[k]:render(m,seq[k])for k in active}
    if keep is None:
        assert rows['full']==rows['dup'] and rows['u33']==rows['u33_self']==rows['u33_noop']
    return first,dict(answers=rows,seconds=elapsed,first_seconds=tt-t0,positions=past,history_sha=tensor_id(ids),
            suffix=ids.size(1),steps=step+1,trace=qo.stats)
@torch.no_grad()
def fixed(m,p,f,ids):
    z,out=gen(m,p,ids)
    start=clock()
    raw=m.net(**f,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
    native=m.net.generate(**f,use_cache=True,max_new_tokens=24,do_sample=False,num_beams=1,repetition_penalty=1.)
    ans=render(m,native[0,f['input_ids'].size(1):].tolist())
    lp=raw.double().log_softmax(-1)
    out.update(native=ans,native_sec=clock()-start,native_seq=ans==out['answers']['full'],
      first_agree=bool(z[0].argmax()==raw.argmax()),native_max=float((z[0]-raw).abs().max()),
      native_kl=float((lp.exp()*(lp-z[0].double().log_softmax(-1))).sum()),diagnostic=metrics(z))
    return z,out
def probes(m,p,ids,out,z):
    ref=out['answers']['full'];h=ref['ids'][:4]
    if len(h)<4 and ref['eos']:h.append(m.ends[0])
    t=clock()
    with torch.no_grad():
        control=Attention(p);v,_=control.run(m,ids,tr.DynamicCache())
        assert torch.equal(v[:,0],z)
        repeat_sec=clock()-t
        # No patch is used as a multi-position teacher. Measure only the time for this path.
        start=clock();tok=torch.cat((ids,ids.new_tensor([h[:-1]])),1)
        y,_=control.run(m,tok,None,0,len(h));tt=clock()-start
    start=clock()
    with torch.enable_grad():
        ctl=Attention(p,None,True)
        y,_=ctl.run(m,ids,None)
        forward_sec=clock()-start
        tok=z[0].argmax()
        begin=clock()
        (grad,)=torch.autograd.grad(y[INDEX['u33'],0,tok],ctl.leaf)
        vt=clock()-begin
        assert torch.isfinite(grad).all()and grad.abs().max()>0
    return dict(repeat=repeat_sec,teacher=tt,T=len(h),vjp_forward=forward_sec,vjp=vt,
                vjp_abs=float(grad.abs().max()),vjp_same=bool(torch.equal(y[:,0].detach(),z)))
def one(m,ix,src,im,qs,job,check):
    torch.cuda.reset_peak_memory_stats()
    t0=clock();p=build(m,im);t1=clock()
    folder=None
    if check:
        folder=job/f'codes{ix:04d}';folder.mkdir()
    code=code_page(p,folder);t2=clock()
    a,b=[q['q']for q in qs]
    f,ids=bind(m,p,im,a)
    z,one=fixed(m,p,f,ids)
    probe=probes(m,p,ids,one,z)if check else None
    teacher=one['answers']['full']['text']
    f,ts=bind(m,p,im,a,teacher,b)
    _,two=fixed(m,p,f,ts)
    own={};groups=[];by_text={}
    # Group only identical first-answer strings. Every donor sees the recipient's exact history.
    for k,v in one['answers'].items():by_text.setdefault(v['text'],[]).append(k)
    for ans,keys in by_text.items():
        if ans==teacher:
            now=two
        else:
            _,toks=bind(m,p,im,a,ans,b)
            _,now=gen(m,p,toks,keys)
        for k in keys:own[k]=now['answers'][k]
        groups.append(dict(keys=keys,same=ans==teacher,history_sha=now['history_sha'],suffix=now['suffix'],seconds=now['seconds']))
    assert set(own)==set(NAMES)
    return dict(index=ix,src=src,qids=[q['id']for q in qs],n=p.n,s=p.s,cut=p.cut,start=p.start,grid=p.grid.tolist(),
      image_prefix_sha=tensor_id(p.ids),position_sha=tensor_id(p.pos),codes=code,first=one,second=two,own=own,groups=groups,
      timing=dict(prefill=t1-t0,encode=t2-t1,probe=probe,total=clock()-t0),peak=int(torch.cuda.max_memory_allocated()))
def env(m,stage,indices,stem):
    return dict(stage=stage,indices=indices,torch=str(torch.__version__),transformers=tr.__version__,device=torch.cuda.get_device_name(),
       uuid=str(torch.cuda.get_device_properties(0).uuid),cuda=torch.version.cuda,python=sys.version,source=m.source,model=m.mp.name,
       files={f.name:digest(f)for f in m.mp.glob('*.json')},weights={f.name:f.stat().st_size for f in m.mp.glob('*.safetensors')},
       inputs={s:digest(stem+s)for s in ('.json','.zip')},split=digest('split.json'),driver=digest(__file__),
       core=digest(core.__file__),codec=digest(codec.__file__),bits=digest(bits.__file__),dialog=digest(io8.__file__),
       arms=ARMS,layouts=LAY,controlled=[A,R,POST],heads=[28,H,D],window=False,stop=m.ends,argv=sys.argv)
def main():
    name,stage=sys.argv[1:3];assert stage in ('smoke','qwen')
    split=json.loads(Path('split.json').read_bytes())
    indices=split[stage]
    assert len(set(indices))==len(indices)==(4 if stage=='smoke'else 8)
    assert split['qwen']==split['dev'][:8]and not set(split['smoke'])&set(split['dev'])
    assert torch.cuda.device_count()==1
    stem=os.environ.get('Q9_DIALOG',str(R8/'dialog96'))
    if not Path(stem+'.json').is_file() and Path('dialog96.json').is_file():stem='dialog96'
    assert digest(stem+'.json')=='b3bf5eadbab5e2af86f692a574aba37f62ab72ca7d39204f32a2786bb825c4c4'
    assert digest(stem+'.zip')=='3813737e00a4c7c512f99bb4915d8a10c6f7b165557e530a0d32d087838741cb'
    path=Path(name);path.mkdir(exist_ok=False);start=time.perf_counter()
    m=load();save(path/'env.json',env(m,stage,indices,stem))
    print('loaded',m.mp.name,indices,len(ARMS),round(clock()-start,2),flush=True)
    for j,ix in enumerate(indices):
        i,src,im,qs=next(io8.cases(stem,ix,ix+1))
        assert ix==i
        row=one(m,i,src,im,qs,path,j==0)
        save(path/f'i{j:04d}.json',row)
        print(j,ix,row['n'],round(row['timing']['total'],2),row['peak'],[(row[t]['native_seq'],row[t]['native_kl']) for t in ('first','second')],flush=True)
    print('completed',name,len(indices),round(clock()-start,2),flush=True)
if __name__=='__main__':main()

