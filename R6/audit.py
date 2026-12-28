"""Compare the controlled continuation to the original multimodal prefill with the identical intervention.
Also compare the masked intervention to real owner-wise row gathering. No answers used."""
from pathlib import Path
import json,time,math,sys,torch
import engine as e
from engine import ORIG,Model,write,digest,Read,functions,info
def contrast(x,y):
    z=torch.stack([x,y]).double().log_softmax(-1)
    return dict(same=bool(x.argmax()==y.argmax()),kl=float((z[0].exp()*(z[0]-z[1])).sum()),err=float((x-y).abs().max()))
class Native:
    def __init__(self,model,p,low):
        self.model=model;self.p=p;self.low=low;self.seen=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.model.layers.get(id(mod))
        if i is None or i not in self.low:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i)
        p=self.p;assert q.size(2)==k.size(2)==p.length
        if attention_mask is None:
            mat=torch.full((p.length,p.length),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)[None,None]
        else:
            mat=attention_mask[:,:,:,:k.size(2)].clone()
            if mat.dtype==torch.bool:mat=torch.zeros_like(mat,dtype=q.dtype).masked_fill(~mat,-torch.inf)
        mat[:,:,p.end:,p.lose]=-torch.inf;mat[:,:,p.end:,p.keep]=math.log(p.n/p.m)
        kw.pop('is_causal',None)
        return ORIG(mod,q,k,v,mat,is_causal=False,**kw)
def native(m,p,f,low):
    ctrl=Native(m,p,low)
    functions['sdpa']=ctrl
    try:out=m.net(**f,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
    finally:functions['sdpa']=ORIG
    assert ctrl.seen==sorted(low)
    return out
class Compact(Read):
    def __init__(self,p,low):
        super().__init__(p,[low])
        self.owned={};self.low=low
        mask=torch.ones(p.end,dtype=torch.bool,device='cuda');mask[p.lose]=False
        gather=torch.where(mask)[0];self.where=torch.searchsorted(gather,p.keep)
        for i,j in enumerate(p.model.rule['owner']):
            assert (i in low)==(j in low)
            if i==j:self.owned[i]=tuple(u.index_select(2,gather) if i in low else u.clone()for u in p.blocks[i])
        self.logical=sum(a.numel()*a.element_size()for row in self.owned.values() for a in row)
        self.physical=sum(a.untyped_storage().nbytes()for row in self.owned.values()for a in row)
        assert self.logical==self.physical
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i)
        a,b=self.owned[self.p.model.rule['owner'][i]]
        K=torch.cat([a,k],2);V=torch.cat([b,v],2)
        L=q.size(2);M=torch.zeros(1,1,L,K.size(2),dtype=q.dtype,device='cuda')
        if L>1:M[:,:,:,-L:]=torch.full((L,L),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)
        if i in self.low:M[:,:,:,self.where]=math.log(self.p.n/self.p.m)
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,M,is_causal=False,**kw)
@torch.inference_mode()
def main():
    job,tag=sys.argv[1:3];path=Path(job);path.mkdir(exist_ok=False);m=Model(tag)
    write(path/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv))
    st=time.time();j=0;L=set(range(m.L))
    for dataset in ['doc','chart']:
        for r in e.iterate(dataset,0,4):
            p=m.capture(r);p.check();f=m.prepare(r)[0]
            v=dict(src=r['source'],qid=r['qid'],set=dataset,input=info(p),tests={})
            y=native(m,p,f,[]);assert torch.equal(p.native_score,y)
            # Same image, length and modality flags, permute only question positions near the end.
            alt={k:t.clone()for k,t in f.items()};ix=alt['input_ids']
            assert ix.size(1)>p.end+8
            ix[:,p.end+3:-3]=ix[:,p.end+3:-3].flip(-1)
            assert not torch.equal(ix,f['input_ids'])
            copy=e.Prefix(m,alt,p.idx,p.end,p.src)
            functions['sdpa']=copy.catch
            try:m.net(**alt,use_cache=True,return_dict=True,logits_to_keep=1)
            finally:functions['sdpa']=ORIG
            v['suffix_error']=max(float((a-b).abs().max())for x,w in zip(p.blocks,copy.blocks)for a,b in zip(x,w))
            assert v['suffix_error']==0 and len(copy.blocks)==m.L
            del copy
            for name,ids in [('high',[]),('drop',m.rule['groups']['center']),('global',sorted(L-set(m.rule['source_rows']['global']))),('equal',sorted(L-set(m.rule['source_rows']['equal_cost'])))]:
                z=native(m,p,f,ids)
                replay=Read(p,[ids]).forward(p.suffix)[0][0,-1]
                record=dict(direct=contrast(z,replay),native_damage=contrast(y,z))
                if name!='drop':
                    comp=Compact(p,ids)
                    cut=comp.forward(p.suffix)[0][0,-1]
                    record.update(compact=contrast(replay,cut),bytes=comp.physical)
                    del comp
                v['tests'][name]=record
            assert v['tests']['global']['bytes']==v['tests']['equal']['bytes']
            write(path/f'i{j:04d}.json',v);j+=1
            print(j,round(time.time()-st,1),flush=True)
    print('completed',j)
if __name__=='__main__':main()