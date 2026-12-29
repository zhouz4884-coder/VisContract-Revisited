"""R10 Qwen2.5-VL-7B. Explicit input objects only. No dataset discovery, labels or search."""
from pathlib import Path
from types import SimpleNamespace as Obj
from contextlib import contextmanager
import hashlib,os,sys,inspect,json,math
import torch

DT=torch.bfloat16
LAYERS=28
H=4
QH=28
D=128
GROUP=QH//H
REV='cc594898137f460bfe9f0759e9844b3ce807cfb5'
SOURCE='f5051523300145f66de080765c06bd8080350c15692c096d2c38e73fe9d03099'
NOTE='\nAnswer with the shortest answer supported by the document. Output only the answer.'
PINS={
 'config.json':'77d9ec7321cc572e3579e2c84799c9cadaded63c49ce93b101733349fc330c43',
 'generation_config.json':'0a3aea82869fe29f20dc95ccf3e2bcff380eca1f5ad6447a4a4b37110b08e43e',
 'model.safetensors.index.json':'73b333b0b16e5286ddba615d2caebcd495cf7e616f52eb217a81781393d79de9',
 'preprocessor_config.json':'f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0',
 'chat_template.json':'ad60d90252ed0b0705ba14e2d0ad0fec0beac1ea955642b54059b36052d8bc96',
 'tokenizer.json':'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539',
 'tokenizer_config.json':'4abd3520120e266da84c0864fee064d1fb10806f02225911a47253dd38dc5f56',
 'vocab.json':'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'}
SIZES=[3900233256,3864726320,3864726424,3864733680,1089994880]
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hash_tensor(x):return hashlib.sha256(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
def regular(p):
    p=Path(os.path.abspath(os.fspath(p)))
    if p.resolve(strict=True)!=p or p.is_symlink():raise ValueError('path must be direct')
    return p
def rule(max_len):
    ids=list(range(LAYERS))
    return dict(tag='Q',repo='Qwen2.5-VL-7B-Instruct',n=LAYERS,full=ids,owner=ids.copy(),shared=0,
        heads=H,query_heads=QH,global_dim=D,local_dim=D,price=[4*H*D]*LAYERS,window=int(max_len),
        window_kind='max_position_embeddings',sliding_window=None,sources={'global':ids.copy()})
def lookup(mp=None):
    # Only the known five shards and the named index/config/tokenizer paths belong to this checkpoint.
    if mp is None:
        mp=os.environ.get('Q10_MODEL')
    if mp is None:
        mp=Path(os.environ['DISK'])/'VLAtest/baseline_matrix_v3/data/models/Qwen2.5-VL-7B-Instruct'/REV
    mp=regular(mp)
    assert mp.name==REV and mp.is_dir()
    for name,expected in PINS.items():
        assert digest(regular(mp/name))==expected,name
    sizes={f'model-{i:05d}-of-00005.safetensors':n for i,n in enumerate(SIZES,1)}
    assert set(json.loads((mp/'model.safetensors.index.json').read_bytes())['weight_map'].values())==set(sizes)
    for name,n in sizes.items():
        assert regular(mp/name).stat().st_size==n,name
    return mp,sizes
def load(mp=None):
    import transformers as tr
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as ATT
    if tr.__version__!='4.57.6':raise RuntimeError('Qwen requires the original Transformers 4.57.6 environment')
    assert torch.cuda.device_count()==1
    mp,weights=lookup(mp)
    proc=tr.AutoProcessor.from_pretrained(str(mp),local_files_only=True,trust_remote_code=False,max_pixels=3072*28*28)
    net=tr.Qwen2_5_VLForConditionalGeneration.from_pretrained(str(mp),local_files_only=True,trust_remote_code=False,
        use_safetensors=True,torch_dtype=DT,device_map={'':'cuda:0'},attn_implementation='sdpa').eval().requires_grad_(False)
    source=digest(inspect.getfile(type(net)));assert source==SOURCE
    lm=net.model.language_model;cfg=net.config.text_config;layers=list(lm.layers)
    assert len(layers)==LAYERS and cfg.num_key_value_heads==H and cfg.num_attention_heads==QH
    assert cfg.hidden_size==QH*D and not getattr(cfg,'use_sliding_window',False)
    assert not getattr(cfg,'num_kv_shared_layers',0) and cfg._attn_implementation=='sdpa'
    for i,l in enumerate(layers):
        h=l.self_attn
        assert h.layer_idx==i and h.num_key_value_groups==GROUP and not h.sliding_window
        assert h.head_dim==D and math.isclose(float(h.scaling),D**-.5)
    for key in ('k_proj','v_proj'):
        assert len({getattr(l.self_attn,key).weight.data_ptr()for l in layers})==LAYERS
    eos=net.generation_config.eos_token_id
    ends=eos if isinstance(eos,list)else [eos]
    assert ends==[151645,151643]
    meta=rule(cfg.max_position_embeddings)
    env=dict(key='Q',prior=meta,device=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=str(torch.__version__),cuda=torch.version.cuda,version=tr.__version__,py=sys.version,source=source,
        processor=type(proc).__name__,model=type(net).__name__,marker=net.config.image_token_id,stop=ends,
        engine=digest(__file__),revision=REV,config=PINS['config.json'],files=PINS,weight_files=weights,
        attention=digest(inspect.getfile(ATT['sdpa'])),arch=cfg.model_type,layers=['full_attention']*LAYERS,
        scaling=[float(l.self_attn.scaling)for l in layers])
    m=Obj(tag='Q',L=LAYERS,mp=mp,source=source,env=env,rule=meta,net=net,lm=lm,marker=net.config.image_token_id,
          proc=proc,tt=proc.tokenizer,ends=ends,device=torch.device('cuda:0'),tr=tr,attention=ATT,native_op=ATT['sdpa'])
    m.answer=lambda seq:answer(m,seq)
    m.native=lambda f:native(m,f)
    m.capture=lambda image,src:capture(m,image,src)
    return m

def turns(q1,answer=None,q2=None):
    assert isinstance(q1,str)
    x=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q1+NOTE)])]
    if q2 is not None:
        assert isinstance(answer,str)and isinstance(q2,str)
        x.extend([dict(role='assistant',content=answer),dict(role='user',content=[dict(type='text',text=q2+NOTE)])])
    return x
def formatted(m,q1,answer=None,q2=None):
    return m.proc.apply_chat_template(turns(q1,answer,q2),tokenize=False,add_generation_prompt=True)
def answer(m,seq):
    n=next((j for j,t in enumerate(seq)if t in m.ends),len(seq))
    return dict(ids=seq[:n],text=m.tt.decode(seq[:n],skip_special_tokens=True).strip(),eos=n<len(seq))
@torch.no_grad()
def native(m,f):
    out=m.net.generate(**f,max_new_tokens=24,do_sample=False,num_beams=1,use_cache=True,repetition_penalty=1.)
    return answer(m,out[0,f['input_ids'].size(1):].tolist())
def _length(p,length,extra):
    assert p.start==p.s+p.n
    assert p.start+p.delta>0
    assert max(p.start,p.start+p.delta)+length+extra<p.model.rule['window']
def _prepare(m,image,q1,answer=None,q2=None):
    raw=formatted(m,q1,answer,q2)
    r=m.proc(text=[raw],images=[image],return_tensors='pt')
    f={k:v.to(m.device,dtype=DT if v.is_floating_point()else v.dtype)for k,v in r.items()if torch.is_tensor(v) and k!='token_type_ids'}
    ids=f['input_ids'];assert ids.size(0)==1 and f['attention_mask'].all().item()
    ix=(ids[0]==m.marker).nonzero().flatten();s=int(ix[0]);end=int(ix[-1])+1
    assert 0<s<end<ids.size(1) and end-s==len(ix)
    assert ids[0,end].item()==m.tt.convert_tokens_to_ids('<|vision_end|>')
    pos=m.net.model.get_rope_index(input_ids=ids,image_grid_thw=f['image_grid_thw'],attention_mask=f['attention_mask'])[0]
    logical=int(pos[0,0,end])
    x=torch.arange(logical,logical+ids.size(1)-end,device=ids.device)
    assert pos.size(0)==3 and torch.equal(pos[:,:,end:],x[None,None,:].expand(3,1,-1))
    return f,s,end,pos,logical-end
def suffix(p,q1,answer=None,q2=None):
    m=p.model
    ids=m.tt(formatted(m,q1,answer,q2),add_special_tokens=False).input_ids
    assert ids.count(m.marker)==1
    seq=ids[ids.index(m.marker)+1:]
    assert seq and seq[0]==m.tt.convert_tokens_to_ids('<|vision_end|>')
    _length(p,len(seq),24)
    return seq
class Page(Obj):
    def seq(self,turn,answer=None):
        if turn==0:return self._first
        assert turn==1 and answer is not None and len(self.qs)==2
        return suffix(self,self.qs[0]['q'],answer,self.qs[1]['q'])
    def teacher(self):
        return self._teacher
    def histories(self):
        return [self.seq(0)] if self.is_cal else [self.seq(0),self.seq(1,self._teacher[0]['text'])]

def from_archive(m,s,N,delta,src=''):
    assert s>0 and N>0 and delta<=0 and s+N+delta>s
    return Page(model=m,src=src,n=N,N=N,start=s+N,end=s+N,s=s,cut=s+N,delta=delta,position_rank=3)
@torch.no_grad()
def capture(m,image,src):
    # The only text here is the fixed image-only template with the common instruction.
    f,s,end,pos,delta=_prepare(m,image,'')
    p=from_archive(m,s,end-s,delta,src)
    _length(p,f['input_ids'].size(1)-end,24)
    feed={k:(v[:,:end].contiguous() if k in ('input_ids','attention_mask') else v)for k,v in f.items()}
    feed['position_ids']=pos[:,:,:end].contiguous()
    out=m.net.model(**feed,use_cache=True,return_dict=True)
    p.blocks=[tuple(out.past_key_values[i][:2])for i in range(LAYERS)]
    p.full=p.blocks
    p.pos=feed['position_ids'];p.ids=feed['input_ids'];p.grid=f['image_grid_thw'];p.pixels=f['pixel_values']
    p.visual_idx=torch.arange(s,end,device=m.device)
    assert len({x.data_ptr()for kv in p.blocks for x in kv})==2*LAYERS
    assert all(x.shape==(1,H,end,D)and x.dtype==DT for kv in p.blocks for x in kv)
    assert suffix(p,'')==f['input_ids'][0,end:].tolist()
    return p
def bind(p,image,q1,answer=None,q2=None):
    f,s,end,pos,delta=_prepare(p.model,image,q1,answer,q2)
    assert (s,end,delta)==(p.s,p.start,p.delta)
    assert torch.equal(p.ids,f['input_ids'][:,:end]) and torch.equal(p.pos,pos[:,:,:end])
    assert torch.equal(f['pixel_values'],p.pixels) and torch.equal(p.grid,f['image_grid_thw'])
    x=suffix(p,q1,answer,q2)
    assert x==f['input_ids'][0,end:].tolist()
    return f,x

def _pick(rows,i,side):
    q=rows[0][i][side]
    if len(rows)==1:return q
    return torch.cat([v[i][side]for v in rows],0)
def _tokens(value,B,device):
    if torch.is_tensor(value):
        x=value.to(device=device,dtype=torch.long)
        if x.ndim==1:x=x[None,:]
        assert x.ndim==2 and x.size(0) in (1,B)and x.size(1)>0
        return x.expand(B,-1),[0]*B
    if len(value) and not isinstance(value[0],(list,tuple)) and not torch.is_tensor(value[0]):
        return torch.as_tensor(value,dtype=torch.long,device=device).view(1,-1).expand(B,-1),[0]*B
    rows=[list(map(int,v))for v in value]
    if len(rows)==1:rows*=B
    assert len(rows)==B and all(rows)
    L=max(map(len,rows));pads=[L-len(v)for v in rows]
    return torch.tensor([[0]*k+row for k,row in zip(pads,rows)],device=device,dtype=torch.long),pads

def _dense(a,b,c,pre,visual,post):
    z=torch.cat([a,b,c],-1)
    values=torch.cat([pre,visual,post],1)
    return z.softmax(-1)@values
def partition(q,ls,ip,v,kt,vt,mask,s,scale,code,kernel,check=None,precision=torch.float32,tile=32):
    """Single batch row. q [QH,T,D], other tensors [H,length,D]. No shared denominator approximations."""
    assert kernel in ('dense','split','shift') and code in ('00','10','01','11')
    assert q.size(0)==GROUP*H and ls.shape==ip.shape==v.shape and ls.size(-2)>s>0
    if kernel=='dense':assert code in ('00','11')
    n=q.size(1);T=kt.size(-2);D0=q.size(-1)
    assert mask.shape==(n,ls.size(1)+T)
    # All image positions are available in this archive. Any -inf that comes from a mask stays -inf.
    lhs,rhs=map(int,code)
    kv=[a[:,s:].to(precision).transpose(1,2)for a in (ls,ip)]
    text_keys=torch.cat((ls[:,:s],kt),1).to(precision).transpose(1,2)
    text_vals=torch.cat((v[:,:s],vt),1).to(precision)
    vv=v[:,s:].to(precision)
    ys=[]
    for off in range(0,n,tile):
        end=min(n,off+tile)
        q0=q[:,off:end].reshape(H,GROUP*(end-off),D0).to(precision)*scale
        m=mask[off:end].to(precision).repeat(GROUP,1)
        mz=torch.cat((m[:,:s],m[:,ls.size(1):]),1)
        text=q0@text_keys+mz
        logits=[q0@u+m[:,s:ls.size(1)] for u in kv]
        za,zb=logits[lhs],logits[rhs]
        def joint(z):
            return _dense(text[:,:,:s],z,text[:,:,s:],text_vals[:,:s],vv,text_vals[:,s:])
        def split():
            alpha=(za.logsumexp(-1,keepdim=True)-text.logsumexp(-1,keepdim=True)).sigmoid()
            return alpha*(zb.softmax(-1)@vv)+(1-alpha)*(text.softmax(-1)@text_vals)
        def shift():
            return joint(zb+(za.logsumexp(-1,keepdim=True)-zb.logsumexp(-1,keepdim=True)))
        funcs={'split':split,'shift':shift,'dense':lambda:joint(za)}
        y=funcs[kernel]()
        if check is not None:
            # Validate local arithmetic on these exact queries, without using the easier path as output.
            y1=split() if kernel!='split'else y
            y2=shift() if kernel!='shift'else y
            control=joint(za) if lhs==rhs else y2
            err=torch.maximum((y1-y2).abs(),(y1-control).abs())
            tol=1.e-5+1.e-4*control.abs() if precision==torch.float32 else 1.e-9+1.e-9*control.abs()
            check.append(torch.stack((err.amax(),(err>tol).sum().to(precision),torch.isfinite(y).all().to(precision))))
        ys.append(y.reshape(QH,end-off,D0).transpose(0,1))
    return torch.cat(ys,0).contiguous()

class Replay:
    def __init__(self,p,tables,alt_tables=None,codes=None,kernel='native',audit=False,precision=torch.float32,recorder=None):
        self.p=p;self.m=p.model;self.B=B=len(tables)
        assert B>=1 and kernel in ('native','dense','split','shift')
        self.kernel=kernel;self.precision=precision;self.recorder=recorder;self.audit=audit;self.local=[]
        self.tables=tables;self.alt=alt_tables
        for bundle in [tables,alt_tables]:
            if bundle is None:continue
            assert len(bundle)==B
            for row in bundle:
                assert len(row)==LAYERS and all(len(pair)==2 for pair in row)
                assert all(x.shape==(1,H,p.start,D) and x.dtype==DT and x.device==tables[0][0][0].device for pair in row for x in pair)
        if kernel=='native':
            assert alt_tables is None and codes is None
        else:
            assert alt_tables is not None and codes is not None and len(codes)==B
            assert set(codes)<=({'00','11'}if kernel=='dense' else {'00','11','10','01'})
            eq=[]
            for row,alt in zip(tables,alt_tables):
                for (k,v),(k1,v1) in zip(row,alt):
                    if v.data_ptr()!=v1.data_ptr():eq.append((v==v1).all())
                    if k.data_ptr()!=k1.data_ptr():eq.append((k[:,:,:p.s]==k1[:,:,:p.s]).all())
            if eq:assert torch.stack(eq).all().item(),'text prefix or V differs between projection endpoints'
        self.codes=codes
        self.device=tables[0][0][0].device
    def local_report(self):
        if not self.local:return dict(comparisons=0)
        v=torch.stack(self.local).cpu()
        return dict(comparisons=len(v),max_abs=float(v[:,0].max()),p95_tilemax=float(v[:,0].double().quantile(.95)),
                    violations=int(v[:,1].sum()),finite=bool(v[:,2].all()))
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;self.seen+=1
        assert i==self.seen-1 and q.size(0)==self.B and q.size(1)==QH and q.size(-1)==D
        assert k.shape==v.shape==(self.B,H,self.past+q.size(2),D)
        assert not kw.get('sliding_window') and not kw.get('dropout') and not kw.get('softcap')
        scale=float(kw['scaling']);assert math.isclose(scale,D**-.5)
        if self.recorder is not None:self.recorder(i,q,k,v,scale,self.mask)
        if self.kernel=='native':
            K=torch.cat((_pick(self.tables,i,0),k),2)
            V=torch.cat((_pick(self.tables,i,1),v),2)
            kw.pop('is_causal',None)
            return self.m.native_op(mod,q,K,V,self.mask,is_causal=False,**kw)
        rows=[]
        for j in range(self.B):
            src=self.tables[j][i];alt=self.alt[j][i]
            rows.append(partition(q[j],src[0][0],alt[0][0],src[1][0],k[j],v[j],self.mask[j,0],
                        self.p.s,scale,self.codes[j],self.kernel,self.local if self.audit else None,self.precision))
        return torch.stack(rows).to(q.dtype),None
    def _start(self,tokens,last,extra):
        x,padding=_tokens(tokens,self.B,self.device)
        self.maxlen=x.size(1)
        assert 1<=last<=self.maxlen-max(padding)
        _length(self.p,self.maxlen,extra)
        self.pads=torch.tensor(padding,device=self.device)
        self.null=torch.arange(self.maxlen,device=self.device)[None,:]<self.pads[:,None]
        return x
    def _step(self,x,cache,past,last):
        self.past=past;self.seen=0;n=x.size(1);b=self.B;cut=self.p.start
        p0=(torch.arange(n,device=self.device)[None,:]+past-self.pads[:,None]).clamp_min(0)
        xyz=(p0+cut+self.p.delta).unsqueeze(0).expand(3,-1,-1)
        M=torch.zeros(b,1,n,cut+past+n,dtype=DT,device=self.device)
        if n>1:M[:,:,:,-n:]=torch.full((n,n),-torch.inf,device=self.device,dtype=DT).triu_(1)
        M[:,:,:,cut:cut+self.maxlen].masked_fill_(self.null[:,None,None,:],-torch.inf)
        self.mask=M
        registry=self.m.attention;previous=registry['sdpa']
        assert previous is self.m.native_op,'unexpected concurrent attention hook'
        registry['sdpa']=self
        try:
            y=self.m.lm(input_ids=x,position_ids=xyz,past_key_values=cache,use_cache=cache is not None,return_dict=True)
            out=self.m.net.lm_head(y.last_hidden_state[:,-last:]).float()
        finally:registry['sdpa']=previous
        assert self.seen==LAYERS
        return out,y.past_key_values
    @torch.no_grad()
    def forward(self,tokens,last=1):
        x=self._start(tokens,last,0)
        return self._step(x,None,0,last)[0]
    @torch.no_grad()
    def answer_rows(self,suffixes,limit=24):
        assert 1<=limit<=24
        x=self._start(suffixes,1,limit)
        past=0;state=self.m.tr.DynamicCache();sequence=[]
        stop=torch.tensor(self.m.ends,dtype=torch.long,device=self.device)
        done=torch.zeros(self.B,dtype=torch.bool,device=self.device)
        for j in range(limit):
            z,state=self._step(x,state,past,1)
            if j==0:first=z[:,0].clone()
            past+=x.size(1);x=z[:,0].argmax(-1,keepdim=True);sequence.append(x[:,0])
            done|=(x==stop[None,:]).any(1)
            if done.all():break
        return first,[answer(self.m,row)for row in torch.stack(sequence,1).tolist()]
    def generate(self,x,limit=24):return self.answer_rows(x,limit=limit)

@torch.no_grad()
def watch(p,x,T=1):
    records={}
    def save(i,q,k,v,scale,mask):
        assert i not in records and q.size(0)==1
        records[i]=(q.float()*scale,k.detach().clone(),v.detach().clone())
    z=Replay(p,[p.blocks],recorder=save).forward(x,last=T)
    assert len(records)==LAYERS and z.shape[:2]==(1,T)
    return z[0],records

def _allowed(m,j,cal):
    import base10
    rows=base10.W['cal' if cal else 'dev']
    assert len(rows)==(12 if cal else 48) and 0<=j<len(rows)
    row=base10.check(j,rows)
    if not cal:assert row['j']==j
    im=base10.image(j,cal)
    p=capture(m,im,row['src'])
    p.j=j;p.idx=row['i'];p.is_cal=bool(cal)
    return p,im
@torch.no_grad()
def base(m,j):
    """Authorized DEV image only. No question is attached to p before enrich()."""
    p,_=_allowed(m,j,False)
    return p
@torch.no_grad()
def _attach(p,im):
    import base10
    cal=p.is_cal;j=p.j
    row=base10.check(j,base10.W['cal' if cal else 'dev'])
    assert p.src==row['src'] and p.idx==row['i']
    p.qs=base10.qmeta(j,cal)
    assert [q['id'] for q in p.qs]==([row['qid']] if cal else row['qids'])
    one=p.qs[0]['q']
    f,p._first=bind(p,im,one)
    del f
    p.sep=[]
    runner=Replay(p,[p.full])
    logits,y=runner.answer_rows([p._first],limit=4 if cal else 24)
    p._teacher=y
    if not cal:
        f,two=bind(p,im,one,y[0]['text'],p.qs[1]['q'])
        del f
        assert p.seq(1,y[0]['text'])==two
        _,y2=runner.answer_rows([two])
        p._teacher.extend(y2)
    return p
@torch.no_grad()
def enrich(p):
    import base10
    assert not p.is_cal
    return _attach(p,base10.image(p.j,False))
@torch.no_grad()
def calpage(m,j):
    p,im=_allowed(m,j,True)
    return _attach(p,im)



