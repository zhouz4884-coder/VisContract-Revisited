"""Complete binary intervention experiment. Labels never used. x_i=1 means block i is reduced to 1/16.
KL uses every vocabulary logit on the same BF16 teacher path; no KL between mismatched text histories."""
import torch,struct,time,json,sys,zipfile,math,hashlib,io,itertools
from pathlib import Path
sys.path.extend([str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'旧课题再选题'/'机会验证')])
import bank as b,layerbank as lb,thinstore as t, v2_probe as a
from bank import DT,sha,write
from torch.nn.functional import linear
def compressed(cache,s,e,order):
    bars=[];err=[]
    for l,(k,v) in enumerate(cache):
        both=[]
        for side,x in enumerate([k,v]):
            u=x[0,:,s:e,:];small=u.index_select(1,order)
            def form(x):
                code,m,_=b.codec(x,2,128,side==0)
                return b.expand(code,m,2,128,side==0)
            hi=form(u);lo=form(small)
            both.append((hi,torch.nn.functional.pad(lo,(0,0,0,e-s-len(order)))))
        bars.append(both)
    return bars
class Switch:
    def __init__(self,cache,s,e,blocks,m,actions):
        self.base=cache;self.s=s;self.e=e;self.n=e-s;self.m=m
        self.blocks=blocks;self.actions=actions;self.masks={};self.pre=True
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        l=mod.layer_idx;g=l//4
        # row 0 is true BF16; other rows have a high or low image state only.
        bit=((self.actions>>g)&1).bool().reshape(-1,1,1,1)
        bs,H,L,D=q.shape
        def states(side,text):
            x=self.base[l][side]
            hi,lo=self.blocks[l][side]
            imp=torch.where(bit,lo[None],hi[None])
            imp[0]=x[0,:,self.s:self.e]
            return torch.cat([x[:,:,:self.s].expand(bs,-1,-1,-1),imp,x[:,:,self.e:].expand(bs,-1,-1,-1),text],dim=2)
        K=states(0,k);V=states(1,v)
        if g not in self.masks:
            mask=t.mk_mask(bs,L,K.size(-2),[])
            mask[:,:,:,self.s:self.s+self.m]=bit*math.log(self.n/self.m)
            mask[:,:,:,self.s+self.m:self.e].masked_fill_(bit,-torch.inf)
            self.masks[g]=mask
        return t.ORIG(mod,q,K,V,self.masks[g],**kw)
def teacher(net,cache,ts,pos,maxpred,stop):
    ids=ts;c=t.DynamicCache()
    for j,(k,v) in enumerate(cache):c.update(k,v,j)
    generated=[]
    for d in range(maxpred-1):
        start=pos if not d else pos+ts.shape[1]+d-1
        pp=torch.arange(start,start+ids.size(1),device='cuda').view(1,1,-1).expand(3,1,-1)
        h=net.model.language_model(input_ids=ids,position_ids=pp,past_key_values=c,use_cache=True,return_dict=True)
        y=int(net.lm_head(h.last_hidden_state[:,-1,:]).float().argmax(-1))
        if y in stop:break
        generated.append(y);ids=ts.new_tensor([[y]])
    return generated
def batch(net,cache,s,e,pos,blocks,m,ts,history,codes):
    inp=torch.cat([ts,ts.new_tensor([history])],1);start=ts.size(1)-1
    nums=[0,0,7]+codes
    actions=torch.tensor(nums,device='cuda')
    ctl=Switch(cache,s,e,blocks,m,actions)
    pp=torch.arange(pos,pos+inp.size(1),device='cuda').view(1,1,-1).expand(3,len(nums),-1)
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctl
    try:
        h=net.model.language_model(input_ids=inp.expand(len(nums),-1),position_ids=pp,use_cache=False,return_dict=True)
        y=net.lm_head(h.last_hidden_state[:,start:,:]).float()
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
    return y
def design():
    rem=torch.tensor([[float(bool(i&(1<<k))) for k in range(7)] for i in range(128)],device='cuda')
    pair=[(i,j) for i,j in itertools.combinations(range(7),2)]
    ids=[0]+[1<<i for i in range(7)]+[(1<<i)+(1<<j) for i,j in pair]
    # Moebius interpolation weights at the all-high corner.
    v=torch.stack([rem[:,i]*rem[:,j] for i,j in pair],1);r=rem.sum(1)
    w2=torch.cat([(1-r+v.sum(1))[:,None],rem*(2-r[:,None]),v],1)
    w1=torch.cat([(1-r)[:,None],rem],1)
    # Exact teacher logit loss for each background-dependent two-variable face.
    faces=[(i,j,s,s|(1<<i),s|(1<<j),s|(1<<i)|(1<<j)) for i,j in pair for s in range(128) if not ((s>>i)&1 or (s>>j)&1)]
    assert len(faces)==672
    return (ids,w1,w2,torch.tensor(faces,device='cuda'))
def loss_sheet(Z,control,des):
    ids,w1,w2,faces=des
    T=control.log_softmax(-1);p=T.exp();F=Z[0].log_softmax(-1);pf=F.exp()
    def loss(z):
        return (p*(T-z.log_softmax(-1))).sum(-1).clamp_min(0)
    true=loss(Z);lf=(pf*(F-Z.log_softmax(-1))).sum(-1).clamp_min(0)
    agg=dict(kl=true,kl_high=lf)
    for d,w in [(1,w1),(2,w2)]:
        pred=[]
        basis=Z[ids[:w.shape[1]]].flatten(1).contiguous()
        for h in range(0,128,16):
            Y=(w[h:h+16]@basis).view(-1,Z.shape[1],Z.shape[2])
            pred.append(loss(Y))
        agg[f'z{d}']=torch.cat(pred)
    for kk in ('z1','z2'):
        assert torch.max((agg[kk][ids[:8 if kk=='z1' else 29]]-true[ids[:8 if kk=='z1' else 29]]).abs())<2e-5
    wins=control.topk(2,-1).indices
    margin=Z.gather(-1,wins.unsqueeze(0).expand(128,-1,-1))
    agg['teacher_pair']=margin[...,0]-margin[...,1]
    agg['agree']=(Z.argmax(-1)==wins[:,0]).float()
    allfaces=[]
    for chunk in faces.split(24):
        ai,aj,s,u,v,w=chunk.unbind(-1)
        zstar=Z[u,0]+Z[v,0]-Z[s,0];z11=Z[w,0]
        klstar=loss(zstar[:,None,:].expand(-1,1,-1))[:,0] if T.shape[0]==1 else (p[:1]*(T[:1]-zstar.log_softmax(-1))).sum(-1)
        measured=true[w,0]-true[u,0]-true[v,0]+true[s,0]
        fwd=true[w,0]-klstar
        curvature=klstar-true[u,0]-true[v,0]+true[s,0]
        assert float((measured-fwd-curvature).abs().max())<1e-4
        change=z11-zstar;direction=((pf[0]-p[0])*change).sum(-1)
        offset=measured-(lf[w,0]-lf[u,0]-lf[v,0]+lf[s,0])
        assert float((offset-direction).abs().max())<.002
        mixed=(p[0]*(change-(p[0]*change).sum(-1,keepdim=True)).square()).sum(-1)
        allfaces.append(torch.stack([measured,fwd,curvature,mixed,offset],1))
    tables={k:v.T.cpu().tolist() for k,v in agg.items()}
    return dict(tables=tables,teacher_top=wins.tolist(),faces=torch.cat(allfaces).cpu().tolist())
@torch.inference_mode()
def main():
    job,source,qs,style,lo,hi=sys.argv[1:7]
    d=Path(job);d.mkdir(exist_ok=False)
    t0=time.time();b.write(d/'env.json',dict(**t.env(),script=sha(__file__),source=sha(source),argv=sys.argv))
    net,proc=b.model();tk=proc.tokenizer;stop=net.generation_config.eos_token_id
    if isinstance(stop,int):stop=[stop]
    torch.backends.cuda.matmul.allow_tf32=False
    des=design();rows=t.questions(qs);print('loaded',flush=True)
    ncase=0
    with zipfile.ZipFile(source) as ar:
        om=json.loads(ar.read('index.json'))
        for j in range(int(lo),int(hi)):
            r=rows[j];item=om[r['index']];assert r['id']==item['id']
            raw=ar.read(r['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==item['sha']
            im=b.Image.open(io.BytesIO(raw)).convert('RGB')
            cache,s,e,pos=b.prefix(net,proc,im);n=e-s;m=math.ceil(n/16)
            x,ok,_=a.feats(cache,s,e,torch.float32)
            order=a.block(x,ok,[m]).sort().values
            blocks=compressed(cache,s,e,order)
            # one question per physical source in factorial study
            question=r['qs'][0];tokens=t.suffix(tk,question['q'],style)
            history=teacher(net,cache,tokens,pos,4,stop)
            zs=[];ctrl=None
            for batchidx in range(0,128,16):
                lg=batch(net,cache,s,e,pos,blocks,m,tokens,history,list(range(batchidx,batchidx+16)))
                if not batchidx:
                    ctrl=lg[:3].clone()
                    assert torch.equal(lg[1],lg[3]) and torch.equal(lg[2],lg[10])
                else:assert torch.equal(lg[:3],ctrl)
                zs.append(lg[3:].clone())
            Z=torch.cat(zs);del zs
            assert torch.isfinite(Z).all()
            obj=loss_sheet(Z,ctrl[0],des)
            obj.update(qid=question['id'],page=r['id'],src=item['sha'],N=n,m=m,history=history,
                       history_match=ctrl[0,:len(history)].argmax(-1).tolist()==history,
                       bytes_high=lb.bytesv(n,2,128),bytes_low=lb.bytesv(m,2,128),
                       fixed_bytes=144+(s+1)*28*2048,peak=torch.cuda.max_memory_allocated())
            write(d/f'i{j:04d}.json',obj)
            print(j,round(time.time()-t0,1),obj['history_match'],obj['peak']//2**20,len(history),flush=True)
            del Z,lg,blocks,cache,x
            ncase+=1
    print('completed',ncase)
if __name__=='__main__':main()
