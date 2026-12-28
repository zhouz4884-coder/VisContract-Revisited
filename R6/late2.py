"""Cross the native window with a label-free, matched neutral gap. Alter question-time image access separately from the gap's image access."""
from pathlib import Path
import json,os,time,sys,torch,math
import engine as e
from engine import Model,Read,Prefix,write,ORIG,functions,digest,info
def inputs(m,r):
    data,idx,end=m.prepare(r)
    comp,ii,ee=m.prepare(dict(r,prompt='XYZZY data placeholder'))
    assert ee==end and torch.equal(ii,idx)
    n=min(comp['input_ids'].size(1),data['input_ids'].size(1))
    v=(comp['input_ids'][0,:n]!=data['input_ids'][0,:n]).nonzero()
    cut=int(v[0]) if len(v) else end
    assert 0<=cut-end<32
    return data,idx,end,cut
def insert(m,f,cut,gap):
    if not gap:return f
    tail=m.tt.encode('\nEnd of archived notes. Please answer about the image above.\n',add_special_tokens=False)
    block=m.tt.encode('\nArchived entry. No action is required. End of entry.\n',add_special_tokens=False)
    assert gap>len(tail) and len(block)>0
    ids=(block*math.ceil(gap/len(block)))[:gap-len(tail)]+tail
    assert len(ids)==gap and m.marker not in ids
    out=dict(f)
    for k in ('input_ids','attention_mask','token_type_ids','mm_token_type_ids'):
        if k in f:
            z=f[k];pad=z.new_tensor([ids])if k=='input_ids'else z.new_full((1,gap),int(k=='attention_mask'))
            out[k]=torch.cat([z[:,:cut],pad,z[:,cut:]],1)
    assert 'position_ids'not in f
    return out
class Gap(Prefix):
    def __init__(self,m,f,idx,cut,start,src,hide):
        super().__init__(m,f,idx,cut,src);self.first=start;self.hide=hide;self.exposure=[];self.nchecks=[]
    def catch(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        assert q.size(2)==self.length==k.size(2)
        if attention_mask is None:
            n=self.n;view=torch.ones(self.length-self.end,n,dtype=torch.bool,device='cuda')
        else:
            M=attention_mask[...,self.end:,:self.length].index_select(-1,self.idx)
            view=M if M.dtype==torch.bool else M==0
        self.exposure.append(view.sum(dtype=torch.int64))
        self.nchecks.append(view.numel())
        mask=attention_mask
        if self.hide and self.first<self.end:
            if mask is None:mask=torch.full((self.length,self.length),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)[None,None]
            else:mask=mask.clone()
            mask[:,:,self.first:self.end,self.idx]=False if mask.dtype==torch.bool else -torch.inf
        return super().catch(mod,q,k,v,mask,**kw)
class Query(Read):
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        idx=self.p.model.layers.get(id(mod))
        if idx is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(idx);p=self.p;batch,_,n,_=q.shape
        assert k.size(2)==self.history+n
        pk,pv=p.blocks[idx]
        K=torch.cat([pk.expand(batch,-1,-1,-1),k],2)
        V=torch.cat([pv.expand(batch,-1,-1,-1),v],2)
        if idx==0:
            posq=torch.arange(n,device='cuda')[:,None]+p.end+self.history
            posk=torch.arange(K.size(2),device='cuda')[None]
            self.cache_m={}
            for local in (False,True):
                live=posq>=posk
                if local:live=live & ((posq-posk)<p.model.rule['window'])
                mat=torch.zeros(live.shape,dtype=q.dtype,device='cuda').masked_fill_(~live,-torch.inf)
                alt=mat.clone();alt[:,p.idx]=-torch.inf
                self.cache_m[local]=(mat[None,None],alt[None,None])
        base,alt=self.cache_m[p.model.kinds[idx]=='sliding_attention']
        mask=torch.where(self.thin[idx,:,None,None,None],alt,base)
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,mask,is_causal=False,**kw)
def one(m,r):
    f,idx,end,base=inputs(m,r)
    window=m.rule['window'];target=int(idx[0])+window-f['input_ids'].size(1)-24-8
    assert target>32
    result={}
    glob=m.rule['full'];loc=sorted(set(range(m.L))-set(glob))
    plan=[[],glob,loc,list(range(m.L)),[]]
    for name,width in [('short',0),('inside',target),('outside',window+8)]:
        new=insert(m,f,base,width);start=base+width
        row=dict(length=new['input_ids'].size(1),gap=width,image_positions=len(idx),initial=end,cut=start)
        for hide,label in [(False,'normal'),(True,'blocked')]:
            if m.tag=='K':m.net.model.rope_deltas=None
            p=Gap(m,new,idx,start,end,r['source'],hide)
            hk=m.lm.register_forward_pre_hook(p.pos_hook,with_kwargs=True)
            functions['sdpa']=p.catch
            try:z=m.net(**new,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
            finally:hk.remove();functions['sdpa']=ORIG
            counts=torch.stack(p.exposure)
            totals=torch.tensor(p.nchecks,device='cuda')
            vis=counts.double()/totals.double()
            print('visibility',r['ix'],name,label, len(vis),int((totals-counts)[glob].sum()),int(counts[loc].sum()),int(totals[loc].sum()),flush=True)
            assert len(vis)==m.L and bool((counts[glob]==totals[glob]).all()),(counts.tolist(),totals.tolist())
            assert bool((vis[loc]==(0 if name=='outside' else 1)).all()),(name,vis.tolist())
            if p.shared:assert torch.stack(p.shared).all()
            ctl=Query(p,plan);lg,answers=ctl.generate()
            assert torch.equal(lg[0],lg[-1])and answers[0]==answers[-1]
            if name=='outside':
                assert all(torch.equal(lg[i],lg[j]) and answers[i]==answers[j]for i,j in [(0,2),(1,3)])
            if r['ix']==0:
                y,ans=Query(p,plan).generate()
                assert torch.equal(y,lg) and ans==answers
            row[label]=dict(out=dict(zip(['full','no_global','no_local','blind'],answers)),top=bool(z.argmax()==lg[0].argmax()),
                    kl_native=float(e.kl(torch.stack([z,lg[0]]))[1]),global_see=float(vis[glob].mean()),local_see=float(vis[loc].mean()))
            del p,ctl
        result[name]=row
    return dict(src=r['source'],qid=r['qid'],index=r['ix'],set=r['tag'],trials=result)
@torch.inference_mode()
def main():
    job,key=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    m=Model(key);write(d/'env.json',dict(**m.env,argv=sys.argv,script=digest(__file__),protocol=digest('延迟提问协议.md')))
    st=time.time();i=0
    for label in ('dev','pics'):
        index=list(range(16))
        if label=='dev':index=[12]+[j for j in index if j!=12]
        for ix in index:
            r=next(e.iterate(label,ix,ix+1))
            value=one(m,r);write(d/f'i{i:04d}.json',value);i+=1
            print(i,label,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',i)
if __name__=='__main__':main()