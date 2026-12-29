"""Additional ORIG audit. Same 8-slot intervention; never uses the comparison results in generation."""
import inspect,torch
import aa10 as a
import aa10_native as n
import aa10_ops as op


def _names(fn):
    f=inspect.unwrap(fn)
    code=getattr(f,'__code__',None)
    return list(code.co_names)if code else []


class Detailed(n.Native):
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        y,w=super().__call__(mod,q,k,v,attention_mask,**kw)
        i=self.page.model.layers.get(id(mod))
        if i is None:return y,w
        src=self.page.model.rule['owner'][i]
        if src not in self.gs:return y,w
        s=self.page.s;e=self.page.start
        pk,pv=self.tables[src]
        K=torch.cat((pk,k),2)
        M=torch.cat((K[:,:,:s],self.alt[src],K[:,:,e:]),2)
        V=torch.cat((pv,v),2)
        ordinary=op.combine_mask(q.size(0),q.size(2),k.size(2),self.padmask,q.device,q.dtype)
        ordinary=torch.nn.functional.pad(ordinary,(e,0),value=0.)
        ordinary[:,:,:,:e]=self.bias[src][:,None,None,:]
        direct,split,shift,_=op.four(q,K,M,V,ordinary,s,e,kw['scaling'])
        z=y.transpose(1,2).float()
        valid=torch.arange(q.size(2),device=q.device)[None]+self.history>=self.padding[:,None]
        def gap(x,r):
            return (x-r).abs().masked_fill(~valid[:,None,:,None],0.).amax((2,3))
        diff=[gap(z,x)for x in (split,shift,direct)]
        diff.extend([gap(z,x.to(y.dtype).float())for x in (split,shift,direct)])
        diff.append(a._err(split,shift,valid)[1])
        if self.step==0 and self.phase in ('first','fixed'):
            ref=op.reference(q[:,:,-1:],K,M,V,ordinary[:,:,-1:],s,e,kw['scaling'])
            checks=[(t[:,:,-1:].double()-ref).abs().amax((2,3)).float()for t in (z,split,shift)]
            self.fp64.append(((self.phase,i),torch.stack(checks,-1)))
        self.detailed.append(((self.phase,self.step,i),torch.stack(diff,-1)))
        return y,w

    def report(self,keep):
        out=super().report(keep)
        layers=self.page.model.lm.layers
        out['unwrapped']={key:_names(x.forward)for key,x in [
            ('model',self.page.model.net),('lm',self.page.model.lm),('layer',layers[0]),('attention',layers[0].self_attn)]}
        out['same_input_columns']=['ORIG_split','ORIG_shift','ORIG_unshifted',
              'ORIG_split_cast','ORIG_shift_cast','ORIG_unshifted_cast','ratio_split_shift']
        out['same_input_fp64_columns']=['ORIG','split','shift']
        detail=torch.stack([v for _,v in self.detailed])
        exact=torch.stack([v for _,v in self.fp64])
        assert torch.isfinite(detail).all()and torch.isfinite(exact).all()
        out['same_input_max_by_slot']=detail.amax((0,2)).tolist()
        out['same_input_fp64']=list(zip([k for k,_ in self.fp64],exact.tolist()))
        chosen=[(k,v)for k,v in self.detailed if k[:2]in keep]
        out['same_input']=list(zip([k for k,_ in chosen],torch.stack([v for k,v in chosen]).tolist()))
        out['local_ok']=out['local_ok']and float(detail[...,6].amax())<=1.
        return out


@torch.inference_mode()
def run_page(p,packets,*,scope='all',probe=False,audit=True,mask_dtype='fp32',orig=None):
    if orig is None:
        import engine4
        orig=engine4.ORIG
    if p.full[0][0].is_cuda:assert not torch.backends.cuda.matmul.allow_tf32
    assert mask_dtype in ('bf16','fp32')and packets
    dtype={'bf16':torch.bfloat16,'fp32':torch.float32}[mask_dtype]
    x,y=p.histories();teacher=a._teacher(p,x,y,len(n.NAMES))
    ret=dict(version=1,scope=scope,probe=probe,audit=audit,mask_dtype=mask_dtype,
             common=[a.ident(x),a.ident(y)],layouts={},detailed=True)
    for key,row in packets.items():
        ls=row['ls'];gs,ip=a._ok(p,ls,row['ip'],scope)
        ctrl=a._replay(p,[ip if j else ls for j in n.SHAPE])
        ctrl.__class__=type('DetailedNativeShiftReplay',(Detailed,ctrl.__class__),{})
        ctrl.detailed=[];ctrl.fp64=[];ctrl.orig=orig
        ctrl.start_watch(p,gs,ls,ip,audit,dtype)
        z=a._run(p,ctrl,n.NAMES,x,y,probe,teacher)
        z['sources']=gs;z['readers']=[i for i,v in enumerate(p.model.rule['owner'])if v in gs]
        ret['layouts'][key]=z
    return ret

